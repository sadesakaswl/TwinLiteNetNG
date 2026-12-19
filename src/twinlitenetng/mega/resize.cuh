#pragma once
// One thread per source component. 2x bilinear with half-pixel centers is
// separable with taps [1,3,3,1]/4; clamping folds the exterior taps back
// onto the boundary both in the forward and in the transposed stencil.
template<bool back,int C>
__device__ __noinline__ void bilinear(int B,int H,int W,float* x,float* y,float* dx,float* dy,bool put) {
    EACH(i,B*H*W*C) {
        int col=i/C%W,row=i/C/W%H;
        int u=(i/C/W*4*W+2*col)*C+i%C;
        int step=2*W*C;
        if constexpr(back) {
            float s=0;
            #pragma unroll
            for(int j=0;j<4;j++) {
                int p=u+(j==0 ? (row?-step:0) : j==3 ? (row+1<H?2*step:step) : (j-1)*step);
                float left=dy[p-(col?C:0)], right=dy[p+(col+1<W?2*C:C)];
                float center=dy[p]+dy[p+C];
                s+=(j==1||j==2?.75f:.25f)*(.25f*(left+right)+.75f*center);
            }
            store(dx+i,s,put);
        } else {
            #pragma unroll
            for(int j=0;j<2;j++) {
                int offset=j ? (row+1<H ? C*W:0) : (row ? -C*W:0);
                #pragma unroll
                for(int k=0;k<2;k++) {
                    int dc=k ? (col+1<W?C:0) : (col?-C:0);
                    float a=.75f*x[i]+.25f*x[i+dc];
                    float b=.75f*x[i+offset]+.25f*x[i+offset+dc];
                    y[u+j*step+k*C]=.75f*a+.25f*b;
                }
            }
        }
    }
}
