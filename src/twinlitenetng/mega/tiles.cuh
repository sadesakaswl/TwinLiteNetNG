#pragma once
#include "matmul.cuh"

// Four output rows per thread reuse the same weights. The fast path never
// approximates a tensor core operation: use FP32 accumulation throughout.
template<bool back,int C,int K>
__device__ __noinline__ void rows(int N,float* x,float* w,float* b,float* y,bool put) {
    constexpr int M=back?K:C, L=back?C:K;
    EACH(i,N/4*L) {
        int n=(i/L)*4, l=i%L;
        float a=(back || !b) ? 0.f : b[l], d=a, e=a, f=a;
        #pragma unroll
        for(int j=0;j<M;j++) {
            float v=back?w[j*C+l]:w[l*C+j];
            a+=x[n*M+j]*v;
            d+=x[(n+1)*M+j]*v;
            e+=x[(n+2)*M+j]*v;
            f+=x[(n+3)*M+j]*v;
        }
        if constexpr(back) {
            store(y+n*L+l,a,put); store(y+(n+1)*L+l,d,put);
            store(y+(n+2)*L+l,e,put); store(y+(n+3)*L+l,f,put);
        } else {
            y[n*L+l]=a; y[(n+1)*L+l]=d; y[(n+2)*L+l]=e; y[(n+3)*L+l]=f;
        }
    }
}

__device__ __noinline__ void tiled_dw(int N,int C,int K,float* x,float* dy,float* dw,float* db) {
    __shared__ float X[16][17], Y[16][17];
    const int c=threadIdx.x%16, k=threadIdx.x/16;
    int nc=(C+15)/16, nk=(K+15)/16;
    for(int t=blockIdx.x;t<nc*nk*((N+127)/128);t+=gridDim.x) {
        int ci=t%nc*16+c, ki=t/nc%nk*16+k, offset=t/(nc*nk)*128;
        int kj=t/nc%nk*16+c;
        float sum=0,bs=0;
        for(int n=offset;n<min(N,offset+128);n+=16) {
            X[k][c]=(ci<C && n+k<N)?x[(n+k)*C+ci]:0;
            Y[k][c]=(kj<K && n+k<N)?dy[(n+k)*K+kj]:0;
            __syncthreads();
            #pragma unroll
            for(int j=0;j<16;j++) { sum+=Y[j][k]*X[j][c]; bs+=Y[j][k]; }
            __syncthreads();
        }
        if(ki<K && ci<C) atomicAdd(dw+ki*C+ci,sum);
        if(db && ci==0 && ki<K) atomicAdd(db+ki,bs);
    }
}

// Project the 35-channel quarter-scale skip. A thread stays on a fixed
// channel; neighbouring threads read/write neighbouring elements.
__device__ __noinline__ void skip_grad(int N,float* x,float* w,float* dx,float* dw,float* dy,bool put) {
    int tid=blockIdx.x*256+threadIdx.x;
    int c=tid%35, groups=(gridDim.x*256-1-c)/35+1;
    float a[4]={};
    for(int n=tid/35;n<N;n+=groups) {
        float u=x[n*35+c],d=0;
        #pragma unroll
        for(int k=0;k<4;k++) {
            float v=dy[n*4+k]; a[k]+=u*v; d+=v*w[k*35+c];
        }
        store(dx+n*35+c,d,put);
    }
    #pragma unroll
    for(int k=0;k<4;k++) {
        atomicAdd(dw+k*35+c,a[k]);
    }
}

// Narrow Linear reverse: reuse the same dy for the input and parameter
// gradients. Warp-local reductions avoid one atomic per sample.
template<int C,int K>
__device__ __noinline__ void small_grad(int N,float* x,float* w,float* dx,float* dw,float* db,float* dy,bool put) {
    float a[K][C]={}, bias[K]={};
    EACH(i,N) {
        float g[C]={};
        #pragma unroll
        for(int k=0;k<K;k++) {
            float v=dy[i*K+k];
            bias[k]+=v;
            #pragma unroll
            for(int c=0;c<C;c++) {
                a[k][c]+=v*x[i*C+c];
                g[c]+=v*w[k*C+c];
            }
        }
        #pragma unroll
        for(int c=0;c<C;c++) store(dx+i*C+c,g[c],put);
    }
    #pragma unroll
    for(int k=0;k<K;k++) {
        if(db) {
            float v=reduce_warp(bias[k]);
            if(!(threadIdx.x&31)) atomicAdd(db+k,v);
        }
        #pragma unroll
        for(int c=0;c<C;c++) {
            float v=reduce_warp(a[k][c]);
            if(!(threadIdx.x&31)) atomicAdd(dw+k*C+c,v);
        }
    }
}

template<bool back>
__device__ __noinline__ bool specialized(int N,int C,int K,float* x,float* w,float* b,float* y,
                                         float* dx,float* dw,float* db,float* dy,bool put) {
    if(N%4 || N<512) return false;
    if(back && C==35 && K==4 && !db && gridDim.x>=5) {
        skip_grad(N,x,w,dx,dw,dy,put); return true;
    }
    if(!b && N%32==0 && (C==35 || C==32) && (K==32 || K==35)) {
        project32(N,back?K:C,back?C:K,back?dy:x,w,back?dx:y,back,!back||put);
        if constexpr(back) project_dw(N,C,K,x,dy,dw);
        return true;
    }
    #define PAIR(c,k) case (c)*128+(k): if constexpr(back && c<=8 && k<=8) { small_grad<c,k>(N,x,w,dx,dw,db,dy,put); return true; } else rows<back,c,k>(N,back?dy:x,w,b,back?dx:y,put);break;
    switch(C*128+K) {
        PAIR(4,2) PAIR(4,4) PAIR(4,8) PAIR(7,8) PAIR(8,4) PAIR(8,16)
        PAIR(16,8) PAIR(16,16) PAIR(32,32) PAIR(35,32) PAIR(35,35) PAIR(64,16) PAIR(35,4)
        default: return false;
    }
    #undef PAIR
    if constexpr(back) {
        tiled_dw(N,C,K,x,dy,dw,db);
    }
    return true;
}

// Fuse reverse spatial gather and coefficient reduction: each thread
// visits one input element per iteration and reuses the same center, stride
// and padding across taps. Accumulate partials before atomics.
template<bool back,int R,int S,int SH,int SW>
__device__ __noinline__ void depth(int B,int H,int W,int C,int D,float* x,float* w,float* y,
                                  float* dx,float* dw,float* dy,bool put) {
    int OH=H/SH,OW=W/SW,rows=back?H:OH,cols=back?W:OW;
    int positions=B*rows*cols;
    int pitch=back && C==7 ? 8 : C;
    int chunks=min((positions+3)/4,(int)(gridDim.x*256*2/pitch));
    EACH(i,chunks*pitch) {
        int c=i%pitch;
        float partial[R*S]={};
        for(int u=c<C?i/pitch:positions;u<positions;u+=chunks) {
            int b=u/(rows*cols), r=u/cols%rows, s=u%cols;
            float acc=0;
            #pragma unroll
            for(int a=0;a<R;a++) {
                int h=back?r+(R/2-a)*D:r*SH+(a-R/2)*D;
                if(unsigned(h)>=H || (back && h%SH)) continue;
                #pragma unroll
                for(int j=0;j<S;j++) {
                    int v=back?s+(S/2-j)*D:s*SW+(j-S/2)*D;
                    if(unsigned(v)>=W || (back && v%SW)) continue;
                    int m=a*S+j;
                    float val=back?dy[((b*OH+h/SH)*OW+v/SW)*C+c]:x[((b*H+h)*W+v)*C+c];
                    acc+=w[c*R*S+m]*val;
                    if constexpr(back) partial[m]+=x[u*C+c]*val;
                }
            }
            if constexpr(back) store(dx+u*C+c,acc,put);
            else y[u*C+c]=acc;
        }
        if constexpr(back) {
            #pragma unroll
            for(int j=0;j<R*S;j++) {
                float v=partial[j];
                // Adjacent lanes visit adjacent channels; collapse repeated
                // channels before touching the same tiny weight array.
                if((pitch==4 || pitch==8) && !(chunks*pitch%32)) {
                    v+=__shfl_down_sync(0xffffffff,v,16);
                    v+=__shfl_down_sync(0xffffffff,v,8);
                    if(C==4) v+=__shfl_down_sync(0xffffffff,v,4);
                    if(threadIdx.x%32<C) atomicAdd(dw+c*R*S+j,v);
                } else atomicAdd(dw+c*R*S+j,v);
            }
        }
    }
}
