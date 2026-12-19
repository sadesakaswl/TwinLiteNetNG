#pragma once

// Warp-local reductions. All lanes participate even for a masked tail.
__device__ __forceinline__ float reduce_warp(float v) {
    for(int s=16;s;s>>=1) v+=__shfl_down_sync(0xffffffff,v,s);
    return v;
}

// The 7->8 fine projection otherwise round-trips a full half-resolution
// tensor between the linear and RMS kernels. Only training needs that tensor.
template<bool training>
__device__ __noinline__ void fine_projection(const int* code,float* mem) {
    int N=code[5];
    const float *x=mem+code[1], *w=mem+code[2], *scale=mem+code[18], *bias=mem+code[19];
    float *mid=mem+code[4], *y=mem+code[20];
    EACH(n,N) {
        float a[8],sum=0;
        #pragma unroll
        for(int k=0;k<8;k++) {
            float v=0;
            #pragma unroll
            for(int j=0;j<7;j++) v+=x[n*7+j]*w[k*7+j];
            a[k]=v; sum+=v*v;
            if constexpr(training) mid[n*8+k]=v;
        }
        float inv=rsqrtf(sum*.125f+1.e-5f);
        #pragma unroll
        for(int k=0;k<8;k++) {
            float z=a[k]*inv*scale[k]+bias[k];
            y[n*8+k]=z/(1+expf(-z));
        }
    }
}

// Narrow rows: each thread normalizes one whole pixel. One global atomic
// per warp/channel across all iterations for the affine gradients.
template<bool back,int C>
__device__ __noinline__ void pixel(int op, int N, float* x,float* w,float* b,float* y,
                                   float* dx,float* dw,float* db,float* dy,bool put) {
    float a[C]={}, d[C]={};
    const bool bare=op==6;
    EACH(i,N) {
        float xx[C],sum=0,mean=0;
        if(C==8 && op==7) {
            #pragma unroll
            for(int j=0;j<C;j++) mean+=x[i*C+j];
            mean/=C;
        }
        #pragma unroll
        for(int j=0;j<C;j++) {
            float v=x[i*C+j]-mean; xx[j]=v; sum+=v*v;
        }
        float inv=rsqrtf(sum/C+(bare?1.e-6f:1.e-5f));
        float dot=0,avg=0;
        #pragma unroll
        for(int j=0;j<C;j++) {
            float z=xx[j]*inv;
            float u=z*w[j]+(bare?0.f:b[j]);
            float s=bare?1.f:1.f/(1.f+expf(-u));
            if constexpr(back) {
                float g=dy[i*C+j]*s*(1+u*(1-s));
                a[j]+=g*z; d[j]+=g;
                xx[j]=g*w[j]; dot+=xx[j]*z;
                if(C==8 && op==7) avg+=xx[j];
            } else y[i*C+j]=u*s;
        }
        if constexpr(back) {
            #pragma unroll
            for(int j=0;j<C;j++) store(dx+i*C+j,inv*(xx[j]-avg/C-(x[i*C+j]-mean)*inv*(dot/C)),put);
        }
    }
    if constexpr(back) {
        #pragma unroll
        for(int j=0;j<C;j++) {
            float v=reduce_warp(a[j]), f=reduce_warp(d[j]);
            if(!(threadIdx.x&31)) { atomicAdd(dw+j,v); if(!bare) atomicAdd(db+j,f); }
        }
    }
}

// Larger widths: one contiguous row per warp (two elements per lane for C=35).
template<bool back>
__device__ __noinline__ void wide_pixel(int op,int N,int C,float* x,float* w,float* b,float* y,
                                       float* dx,float* dw,float* db,float* dy,bool put) {
    int lane=threadIdx.x%32;
    float a[2]={},d[2]={};
    bool bare=op==6;
    for(int r=blockIdx.x*8+threadIdx.x/32;r<N;r+=gridDim.x*8) {
        float x0=x[r*C+lane], x1=lane+32<C ? x[r*C+lane+32] : 0;
        float sum=reduce_warp(x0*x0+x1*x1);
        float inv=rsqrtf(__shfl_sync(0xffffffff,sum,0)/C+(bare?1.e-6f:1.e-5f));
        float dot=0, g[2];
        #pragma unroll
        for(int j=0;j<2;j++) {
            int c=lane+j*32;
            if(c<C) {
                float z=(j?x1:x0)*inv;
                float u=z*w[c]+(bare?0.f:b[c]);
                float s=bare?1.f:1.f/(1.f+expf(-u));
                if constexpr(back) {
                    float v=dy[r*C+c]*s*(1+u*(1-s));
                    a[j]+=v*z; d[j]+=v;
                    g[j]=v*w[c]; dot+=g[j]*z;
                } else y[r*C+c]=u*s;
            }
        }
        if constexpr(back) {
            float k=__shfl_sync(0xffffffff,reduce_warp(dot),0)/C;
            store(dx+r*C+lane,inv*(g[0]-x0*inv*k),put);
            if(lane+32<C) store(dx+r*C+lane+32,inv*(g[1]-x1*inv*k),put);
        }
    }
    if constexpr(back) {
        for(int c=lane;c<C;c+=32) {
            atomicAdd(dw+c,a[c/32]); if(!bare) atomicAdd(db+c,d[c/32]);
        }
    }
}

// CAAM spatial softmax and ECA/CAAM pooling. Parallelize over pixels,
// not just the few channels. One warp per row, tile a long row in registers.
template<bool back>
__device__ __noinline__ void pool(int op,int B,int S,int C,float* x,float* y,float* dx,float* dy) {
    if constexpr(back) {
        if(op==17) {
            EACH(i,B*S*C) dx[i]+=dy[i/(S*C)*C+i%C]/S;
            return;
        }
    }
    if(op==17 && S>512) {
        __shared__ float red[64];
        for(int r=blockIdx.x;r<B*C;r+=gridDim.x) {
            float sum=0, tmp=0;
            int first=r/C*S*C+r%C;
            for(int j=threadIdx.x;j<S;j+=256) sum+=x[first+j*C];
            mega_norm_reduce2(sum,tmp,red);
            if(!threadIdx.x) y[r]=sum/S;
        }
        return;
    }
    for(int r=blockIdx.x*8+threadIdx.x/32;r<B*C;r+=gridDim.x*8) {
        int start=r/C*S*C+r%C, lane=threadIdx.x%32;
        float sum=0;
        if(op==17) {
            for(int i=lane;i<S;i+=32) sum+=x[start+i*C];
            sum=reduce_warp(sum);
            if(!lane) y[r]=sum/S;
        } else if constexpr(back) {
            for(int i=lane;i<S;i+=32) sum+=y[start+i*C]*dy[start+i*C];
            sum=__shfl_sync(0xffffffff,reduce_warp(sum),0);
            for(int i=lane;i<S;i+=32) {
                int j=start+i*C; dx[j]+=y[j]*(dy[j]-sum);
            }
        } else {
            float mx=-INFINITY;
            for(int i=lane;i<S;i+=32) mx=fmaxf(mx,x[start+i*C]);
            for(int s=16;s;s>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,s));
            for(int i=lane;i<S;i+=32) sum+=expf(x[start+i*C]-mx);
            sum=__shfl_sync(0xffffffff,reduce_warp(sum),0);
            for(int i=lane;i<S;i+=32) y[start+i*C]=expf(x[start+i*C]-mx)/sum;
        }
    }
}

// Linear gradient with split-N reduction. Coalesce loads across adjacent
// channels; each lane reduces one coefficient instead of serializing on dw.
__device__ __noinline__ void linear_grad(int N,int C,int K,float* x,float* w,float* dx,float* dw,float* db,float* dy,bool put=false) {
    if(dx) EACH(i,N*C) {
        int c=i%C, base=i/C*K;
        float sum=0;
        #pragma unroll 4
        for(int j=0;j<K;j++) sum+=dy[base+j]*w[j*C+c];
        store(dx+i,sum,put);
    }
    int count=(C+(db!=nullptr))*K;
    int chunks=min((N+31)/32, (int)(gridDim.x*256*4/count)+1);
    EACH(i,count*chunks) {
        int j=i%count, k=j/C, c=j%C;
        float acc=0;
        if(j>=C*K) {
            for(int n=i/count;n<N;n+=chunks) acc+=dy[n*K+j-C*K];
            atomicAdd(db+j-C*K,acc);
        } else {
            for(int n=i/count;n<N;n+=chunks) acc+=x[n*C+c]*dy[n*K+k];
            atomicAdd(dw+j,acc);
        }
    }
}

// Nano decoder uses GroupNorm with four singleton-channel groups. Each
// thread processes one channel, so we can accumulate dgamma/dbeta locally.
template<bool back>
__device__ __noinline__ void channel_norm(int B,int S,float* x,float* w,float* b,float* y,
                                         float* dx,float* dw,float* db,float* dy,bool put) {
    __shared__ float red[64];
    for(int r=blockIdx.x;r<B*4;r+=gridDim.x) {
        int c=r%4, first=r/4*S*4+c;
        float sum=0,tmp=0;
        for(int j=threadIdx.x;j<S;j+=256) sum+=x[first+j*4];
        mega_norm_reduce2(sum,tmp,red);
        float mean=sum/S; sum=0;
        for(int j=threadIdx.x;j<S;j+=256) {
            float v=x[first+j*4]-mean; sum+=v*v;
        }
        mega_norm_reduce2(sum,tmp,red);
        float inv=rsqrtf(sum/S+.001f);
        float a=0,d=0;
        for(int j=threadIdx.x;j<S;j+=256) {
            int i=first+j*4;
            float z=(x[i]-mean)*inv, u=z*w[c]+b[c], s=1.f/(1.f+expf(-u));
            if constexpr(back) {
                float g=dy[i]*s*(1+u*(1-s));
                d+=g; a+=g*z;
            } else y[i]=u*s;
        }
        if constexpr(back) {
            mega_norm_reduce2(a,d,red);
            if(!threadIdx.x) {atomicAdd(dw+c,a); atomicAdd(db+c,d);}
            for(int j=threadIdx.x;j<S;j+=256) {
                int i=first+j*4;
                float z=(x[i]-mean)*inv, u=z*w[c]+b[c], s=1.f/(1.f+expf(-u));
                float g=dy[i]*s*(1+u*(1-s));
                store(dx+i,inv*w[c]*(g-(d+a*z)/S),put);
            }
        }
    }
}
