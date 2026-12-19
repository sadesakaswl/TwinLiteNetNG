#pragma once
// For dW = dy^T x, reuse both 35-wide rows across a whole block instead
// of re-reading each row three times. Each thread owns a 3x3 submatrix.
__device__ __noinline__ void project_dw(int N,int C,int K,float* x,float* dy,float* dw) {
    __shared__ float X[8][48], G[8][48];
    int tid=threadIdx.x, r=tid/16, c=tid%16;
    float a[3][3]={};
    for(int n=blockIdx.x*8;n<N;n+=gridDim.x*8) {
        #pragma unroll
        for(int i=0;i<2;i++) {
            int j=i*256+tid;
            if(j<384) {
                int p=j/48,k=j%48;
                X[p][k]=k<C ? x[(n+p)*C+k] : 0;
                G[p][k]=k<K ? dy[(n+p)*K+k] : 0;
            }
        }
        __syncthreads();
        #pragma unroll
        for(int t=0;t<8;t++) {
            #pragma unroll
            for(int j=0;j<3;j++) {
                #pragma unroll
                for(int l=0;l<3;l++) a[j][l]+=G[t][r+16*j]*X[t][c+16*l];
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int j=0;j<3;j++) {
        #pragma unroll
        for(int l=0;l<3;l++) {
            int k=r+16*j,h=c+16*l;
            if(k<K && h<C) atomicAdd(dw+k*C+h,a[j][l]);
        }
    }
}

// Nano's 32/35 channel projections. A block keeps the weights for its whole
// run. Each 16x16 thread tile computes 32 rows and either 32 or 35 columns.
// Zero-pad lanes only in shared memory, not in the global activation arena.
__device__ __noinline__ void project32(int N,int C,int K,float* x,float* w,float* y,bool transpose,bool put) {
    __shared__ float X[32][36], W[35][48];
    int tid=threadIdx.x, r=tid/16, k=tid%16;
    for(int j=tid;j<35*48;j+=256) {
        int c=j/48, out=j%48;
        W[c][out]=c<C && out<K ? w[transpose?c*K+out:out*C+c] : 0;
    }
    for(int n=blockIdx.x*32;n<N;n+=gridDim.x*32) {
        for(int j=tid;j<32*36;j+=256) {
            int c=j%36;
            X[j/36][c]=c<C?x[(n+j/36)*C+c]:0;
        }
        __syncthreads();
        float a=0,b=0,d=0,e=0,f=0,g=0;
        #pragma unroll 5
        for(int j=0;j<35;j++) {
            float u=X[r][j],v=X[r+16][j];
            float w0=W[j][k],w1=W[j][k+16],w2=W[j][k+32];
            a+=w0*u; b+=w1*u; d+=w2*u;
            e+=w0*v; f+=w1*v; g+=w2*v;
        }
        __syncthreads();
        float* z=y+(n+r)*K+k;
        store(z,a,put); store(z+16,b,put);
        store(z+16*K,e,put); store(z+16*K+16,f,put);
        if(k+32<K) { store(z+32,d,put); store(z+16*K+32,g,put); }
    }
}
