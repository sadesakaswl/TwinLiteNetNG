#pragma once
// Wide-8 has four equally wide groups. Gather directly from the unsplit image;
// the reverse filter uses the opposite spatial offset. No concat/slice buffers.
template<bool back,int C>
__device__ __noinline__ void mix_spatial(const int* p,float* x,float* w,float* y,
                                        float* dx,float* dw,float* dy) {
    int B=p[0],H=p[1],W=p[2];
    int c=threadIdx.x%C,group=c/(C/4);
    int dilation=group ? p[3+group] : 0;
    int weight=(c-C/4)*9;
    float a[9]={};
    EACH(i,B*H*W*C) {
        if(!group) {
            if constexpr(back) dx[i]+=dy[i]; else y[i]=x[i];
            continue;
        }
        int row=i/C/W%H,col=i/C%W;
        float sum=0;
        #pragma unroll
        for(int j=0;j<9;j++) {
            int dr=(j/3-1)*(back?-dilation:dilation);
            int dc=(j%3-1)*(back?-dilation:dilation);
            if(unsigned(row+dr)<H && unsigned(col+dc)<W) {
                int k=i+(dr*W+dc)*C;
                float v=back?dy[k]:x[k];
                sum+=v*w[weight+j];
                if constexpr(back) a[j]+=x[i]*v;
            }
        }
        if constexpr(back) dx[i]+=sum; else y[i]=sum;
    }
    if constexpr(back) {
        #pragma unroll
        for(int j=0;j<9;j++) {
            float v=a[j];
            if constexpr(C==16) v+=__shfl_down_sync(0xffffffff,v,16);
            if(group && (threadIdx.x%32)<C) atomicAdd(dw+weight+j,v);
        }
    }
}

// ECA, layer scale and residual in one pass. Each CTA stays in one image,
// so parameter and gate gradients can be accumulated without per-pixel atomics.
template<bool back>
__device__ __noinline__ void residual(const int* p,float* x,float* z,float* gate,float* scale,float* y,
                                      float* dx,float* dz,float* dg,float* ds,float* dy) {
    int B=p[0],plane=p[1]*p[2],C=p[2],c=threadIdx.x%C;
    for(int batch=blockIdx.x% B;batch<B;batch+=gridDim.x) {
        int count=(gridDim.x-1-batch)/B+1;
        float s=1.f/(1.f+expf(-gate[batch*C+c])),v=scale[c],sum=0;
        for(int j=blockIdx.x/B*256+threadIdx.x;j<plane;j+=count*256) {
            int i=batch*plane+j;
            if constexpr(back) {
                dx[i]+=dy[i]; dz[i]+=dy[i]*v*s;
                sum+=dy[i]*z[i];
            } else y[i]=x[i]+(z[i]*s)*v;
        }
        if constexpr(back) {
            if(C==16) sum+=__shfl_down_sync(0xffffffff,sum,16);
            if(threadIdx.x%32<C) {
                atomicAdd(ds+c,sum*s);
                atomicAdd(dg+batch*C+c,sum*v*s*(1-s));
            }
        }
    }
}
