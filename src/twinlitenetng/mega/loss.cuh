#pragma once
// Nano two-class FP32 loss. Logits and gradients are padded NHWC, targets are
// cropped by 12 rows on both sides. One contiguous cropped image per sample.
__device__ __noinline__ void loss_head(float* x,float* target,float* dx,float* scratch,
                                       float* loss,int B,int H,int W,float alpha) {
    auto grid=cooperative_groups::this_grid();
    const int plane=(H-24)*W, count=B*plane;
    int tid=blockIdx.x*256+threadIdx.x, stride=gridDim.x*256;
    float invN=1.f/count;
    if(tid<10) scratch[tid]=0;
    grid.sync();
    float totals[10]={};
    for(int p=tid;p<count;p+=stride) {
        int base=(p+(2*(p/plane)+1)*12*W)*2;
        float m=fmaxf(x[base],x[base+1]);
        float a=expf(x[base]-m), b=expf(x[base+1]-m);
        float inv=1.f/(a+b);
        #pragma unroll
        for(int k=0;k<2;k++) {
            float z=x[base+k],y=target[2*p+k];
            float v=expf(-fabsf(z));
            float bce=fmaxf(z,0.f)-y*z+logf(1.f+v);
            float q=expf(-bce),t=1.f-q,wt=.75f-.5f*y;
            totals[k]+=wt*t*t*bce;
            float prob=(k?b:a)*inv;
            totals[2+k]+=y*prob;
            totals[4+k]+=(1.f-y)*prob;
            totals[6+k]+=y*(1.f-prob);
            totals[8+k]+=y;
            // Store the independent focal derivative now, before the grid
            // reduction. The second pass needs no BCE/log recomputation.
            float sigmoid=(z>=0 ? 1.f : v)/(1.f+v);
            dx[base+k]=(sigmoid-y)*wt*(t*t+2.f*bce*t*q)*invN;
        }
    }
    __shared__ float partial[10][8];
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    #pragma unroll
    for(int k=0;k<10;k++) {
        float v=totals[k];
        for(int j=16;j>0;j>>=1) v+=__shfl_down_sync(0xffffffff,v,j);
        if(!lane) partial[k][warp]=v;
    }
    __syncthreads();
    if(threadIdx.x<10) {
        float v=0;
        for(int j=0;j<8;j++) v+=partial[threadIdx.x][j];
        atomicAdd(scratch+threadIdx.x,v);
    }
    grid.sync();
    if(tid==0) {
        float s=0;
        for(int k=0;k<2;k++) {
            float o=scratch[2+k], denom=o+alpha*scratch[4+k]+(1-alpha)*scratch[6+k];
            float inv=1.f/fmaxf(denom,1e-7f);
            bool present=scratch[8+k]>0;
            if(present) s+=.5f*(1.f-o*inv);
            // d(score)/d(prob) = y/D - alpha*O/D² for Tversky.
            scratch[10+k]=present ? inv : 0;
            scratch[12+k]=present && denom>=1e-7f ? -alpha*o*inv*inv : 0;
        }
        float focal=(scratch[0]+scratch[1])*invN, tversky=powf(fmaxf(s,0.f),4.f/3.f);
        loss[18]+=focal;
        loss[19]+=tversky;
        *loss+=focal+tversky;
        scratch[14]=(-2.f/3.f)*powf(fmaxf(s,0.f),1.f/3.f);
    }
    grid.sync();
    for(int p=tid;p<count;p+=stride) {
        int base=(p+(2*(p/plane)+1)*12*W)*2;
        float m=fmaxf(x[base],x[base+1]);
        float a=expf(x[base]-m),b=expf(x[base+1]-m),inv=1.f/(a+b);
        float delta=target[2*p]*scratch[10]+scratch[12]-target[2*p+1]*scratch[11]-scratch[13];
        float grad=(a*inv)*(b*inv)*scratch[14]*delta;
        dx[base]+=grad;
        dx[base+1]-=grad;
    }
}
