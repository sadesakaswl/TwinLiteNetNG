#pragma once
// B=1 used to occupy only 4 blocks for the full decoder reduction. Split
// each channel over the grid. Two-pass variance keeps low-contrast inputs stable.
template<bool back>
__device__ __noinline__ void split_group(int N,float* x,float* w,float* b,float* y,
        float* dx,float* dw,float* db,float* dy,bool put,float* tmp) {
    auto grid=cooperative_groups::this_grid();
    __shared__ float red[64];
    if(grid.thread_rank()<16) tmp[grid.thread_rank()]=0;
    grid.sync();
    int c=blockIdx.x%4;
    int start=blockIdx.x/4*256+threadIdx.x, step=(gridDim.x/4)*256;
    float a=0,d=0;
    for(int j=start;j<N;j+=step) a+=x[4*j+c];
    mega_norm_reduce2(a,d,red);
    if(!threadIdx.x) atomicAdd(tmp+c,a);
    grid.sync();
    float mean=tmp[c]/N;
    a=0;
    for(int j=start;j<N;j+=step) { float z=x[4*j+c]-mean; a+=z*z; }
    mega_norm_reduce2(a,d,red);
    if(!threadIdx.x) atomicAdd(tmp+4+c,a);
    grid.sync();
    float inv=rsqrtf(tmp[4+c]/N+.001f);
    a=0;
    for(int j=start;j<N;j+=step) {
        int i=j*4+c;
        float z=(x[i]-mean)*inv,u=z*w[c]+b[c],s=1.f/(1.f+expf(-u));
        if constexpr(back) {
            float g=dy[i]*s*(1+u*(1-s));
            a+=g*z; d+=g;
        } else y[i]=u*s;
    }
    if constexpr(back) {
        mega_norm_reduce2(a,d,red);
        if(!threadIdx.x) { atomicAdd(tmp+8+c,a); atomicAdd(tmp+12+c,d); }
        grid.sync();
        a=tmp[8+c]; d=tmp[12+c];
        if(blockIdx.x<4 && !threadIdx.x) { dw[c]+=a; db[c]+=d; }
        for(int j=start;j<N;j+=step) {
            int i=j*4+c;
            float z=(x[i]-mean)*inv,u=z*w[c]+b[c],s=1.f/(1.f+expf(-u));
            float g=dy[i]*s*(1+u*(1-s));
            store(dx+i,inv*w[c]*(g-(d+a*z)/N),put);
        }
    }
}
