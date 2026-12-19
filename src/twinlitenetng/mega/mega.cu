// One cooperative grid executes the entire static Nano program. Inter-operator
// temporaries live in global memory, not a fictional chip-sized shared buffer.
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cmath>
__device__ __forceinline__ void store(float* p,float v,bool put) { *p=put?v:*p+v; }
#include "spatial.cuh"
#include "dense.cuh"
#include "norm.cuh"
#include "loss.cuh"
#ifdef NATIVE_MUON
// Expose the precision policy so the benchmark selects torch.optim.Muon.
extern "C" int native_muon_bf16() { return 1; }
#include "optim.cuh"
#else
#include "optim32.cuh"
#endif
#include "stem.cuh"
namespace cg = cooperative_groups;

#define EACH(i, end) for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (end); i += blockDim.x * gridDim.x)

#ifndef BASELINE
#include "fast.cuh"
#include "tiles.cuh"
#include "group.cuh"
#include "mixer.cuh"
#include "resize.cuh"
#endif

template<bool back>
__device__ __noinline__ void misc(int op, const int* p, float* x, float* w, float* y,
                                  float* dx, float* dw, float* dy,int mask) {
    if (op <= 13) {
        const int n=p[0], width=p[1], repeat=p[2];
        EACH(i,n) {
            int j = width==n ? i : (repeat==1 ? i%width : i/(repeat*width)*width+i%width);
            if (op==10 || op==11) {
                if constexpr (back) {
                    store(dx+i,dy[i]*(op==10 ? 1.f : w[j]),mask&1);
                    const float grad=dy[i] * (op==10 ? 1.f : x[i]);
                    if (width==n) store(dw+j,grad,mask&2); else atomicAdd(dw+j, grad);
                } else y[i] = op==10 ? x[i]+w[j] : x[i]*w[j];
            } else {
                const float s=1.f/(1.f+expf(-x[i]));
                if constexpr (back) store(dx+i,dy[i]*s*(op==12 ? (1-s) : (1+x[i]*(1-s))),mask&1);
                else y[i]=op==12 ? s : s*x[i];
            }
        }
    } else if (op==14) { // channel slice or concat segment
        EACH(i,p[0]*p[1]) {
            int r=i/p[1], c=i%p[1], a=r*p[2]+p[4]+c, b=r*p[3]+p[5]+c;
            if constexpr (back) store(dx+a,dy[b],mask&1); else y[b]=x[a];
        }
    } else if (op==15) { // 2x4 CAAM bin permutation
        int H=p[1], W=p[2], C=p[3];
        EACH(i,p[0]*H*W*C) {
            int r=i/C/W%H, c=i/C%W, bin=i/(H*W*C)*8+r/(H/2)*4+c/(W/4);
            int j=((bin*(H/2)+r%(H/2))*(W/4)+c%(W/4))*C+i%C;
            int a=p[4]?j:i, b=p[4]?i:j;
            if constexpr(back) dx[a]+=dy[b]; else y[b]=x[a];
        }
    } else if (op==16) {
        int M=p[1],N=p[2];
        EACH(i,p[0]*M*N) {
            int j=(i/(M*N)*N+i%N)*M+i/N%M;
            if constexpr(back) dx[i]+=dy[j]; else y[j]=x[i];
        }
    } else if (op==17 || op==18) {
        int S=p[1], C=p[2];
        EACH(i,p[0]*C) {
            int first=i/C*S*C+i%C;
            float sum=0;
            if (op==17) {
                if constexpr(back) {
                    for(int j=0;j<S;j++) dx[first+j*C]+=dy[i]/S;
                } else {
                    for(int j=0;j<S;j++) sum+=x[first+j*C];
                    y[i]=sum/S;
                }
            } else if constexpr(back) {
                for(int j=first;j<first+S*C;j+=C) sum+=dy[j]*y[j];
                for(int j=first;j<first+S*C;j+=C) dx[j]+=y[j]*(dy[j]-sum);
            } else {
                float mx=-INFINITY;
                for(int j=first;j<first+S*C;j+=C) mx=fmaxf(mx,x[j]);
                for(int j=first;j<first+S*C;j+=C) sum+=expf(x[j]-mx);
                for(int j=first;j<first+S*C;j+=C) y[j]=expf(x[j]-mx)/sum;
            }
        }
    } else { // CAAM batched matrix products, optionally sharing V over bins
        int B=p[0], M=p[1], K=p[2], N=p[3], share=p[4];
        if constexpr(back) {
            EACH(i,B*M*K) {
                float sum=0;
                int base=(i/(M*K)/share*K+i%K)*N;
                for(int n=0;n<N;n++) sum+=dy[i/K*N+n]*w[base+n];
                dx[i]+=sum;
            }
            EACH(i,B*K*N) {
                float sum=0;
                int base=i/(K*N)*M;
                for(int m=base;m<base+M;m++) sum+=x[m*K+i/N%K]*dy[m*N+i%N];
                int j=i/(K*N)/share*(K*N)+i%(K*N);
                if(share==1) dw[j]+=sum; else atomicAdd(dw+j,sum);
            }
        } else {
            EACH(i,B*M*N) {
                float sum=0;
                int base=i/(M*N)/share*K*N+i%N;
                for(int k=0;k<K;k++) sum+=x[i/N*K+k]*w[base+k*N];
                y[i]=sum;
            }
        }
    }
}

// Fused skip gates / SwiGLU. The fine skip has four learned scale and
// bias values. Reduce gradients within a warp before writing to global memory.
template<bool back>
__device__ __noinline__ void gate(int op,int n,float* x,float* skip,float* p,float* y,
                              float* dx,float* ds,float* dp,float* dy,int mask) {
    int c=threadIdx.x%4;
    float a=0,d=0;
    EACH(i,n) {
        float u=op==20 ? x[i]*p[c]+p[c+4] : (op==21 ? p[i] : x[i]);
        float s=1.f/(1.f+expf(-u));
        if constexpr(back) {
            float g=dy[i]*s*skip[i];
            if(op==22) {
                store(dx+i,g*(1+u*(1-s)),mask&1); store(ds+i,dy[i]*s*u,mask&2);
            } else {
                store(ds+i,dy[i]*s,mask&2);
                float v=g*(1-s);
                if(op==20) { store(dx+i,dy[i]+v*p[c],mask&1); a+=v*x[i]; d+=v; }
                else { store(dx+i,dy[i],mask&1); store(dp+i,v,mask&4); }
            }
        } else y[i]=op==22 ? (u*s)*skip[i] : x[i]+s*skip[i];
    }
    if(back && op==20) {
        for(int j=16;j>=4;j/=2) {
            a+=__shfl_down_sync(0xffffffff,a,j);
            d+=__shfl_down_sync(0xffffffff,d,j);
        }
        if(threadIdx.x%32<4) { atomicAdd(dp+c,a); atomicAdd(dp+c+4,d); }
    }
}

template<bool back>
__device__ __noinline__ void instruction(const int* code,float* mem,float* grad,const int* offsets,bool input_grad,float* tmp) {
    int op=code[0]&255, mask=code[0]>>8; const int* p=code+5;
    bool put=mask&1;
    float *x=mem+code[1], *w=code[2]<0?nullptr:mem+code[2], *b=code[3]<0?nullptr:mem+code[3], *y=mem+code[4];
    float *dx=nullptr,*dw=nullptr,*db=nullptr,*dy=nullptr;
    if constexpr(back) {
        dx=grad+offsets[0]; dw=offsets[1]<0?nullptr:grad+offsets[1];
        db=offsets[2]<0?nullptr:grad+offsets[2]; dy=grad+offsets[3];
        if(!input_grad && op==2 && p[1]==384) return;
    }
    if(op==1 && p[3]==3 && (!back || !input_grad)) { stem<back>(p[0],x,w,y,dx,dw,dy); return; }
#ifndef BASELINE
    if(op==3) {
        if(p[3]==4) bilinear<back,4>(p[0],p[1],p[2],x,y,dx,dy,put);
        else bilinear<back,2>(p[0],p[1],p[2],x,y,dx,dy,put);
        return;
    }
    if(op>=5 && op<=7) {
        int n=p[0]*p[1]*p[2];
        if(p[3]==4) pixel<back,4>(op,n,x,w,b,y,dx,dw,db,dy,put);
        else if(p[3]==8) pixel<back,8>(op,n,x,w,b,y,dx,dw,db,dy,put);
        else if(p[3]==16) pixel<back,16>(op,n,x,w,b,y,dx,dw,db,dy,put);
        else wide_pixel<back>(op,n,p[3],x,w,b,y,dx,dw,db,dy,put);
        return;
    }
    if(op==8) {
        if(p[0]==1 && gridDim.x%4==0) split_group<back>(p[1]*p[2],x,w,b,y,dx,dw,db,dy,put,tmp);
        else channel_norm<back>(p[0],p[1]*p[2],x,w,b,y,dx,dw,db,dy,put);
        return;
    }
    if(op==17 || (op==18 && p[1]>32)) { pool<back>(op,p[0],p[1],p[2],x,y,dx,dy); return; }
#ifndef UNTILED
    if(op==9 && specialized<back>(p[0],p[1],p[2],x,w,b,y,dx,dw,db,dy,put)) return;
    if(op==1 && p[10]>1) {
        #define FILTER(r,s,h,v) if(p[5]==r && p[6]==s && p[7]==h && p[8]==v) { depth<back,r,s,h,v>(p[0],p[1],p[2],p[3],p[9],x,w,y,dx,dw,dy,put); return; }
        FILTER(3,3,1,1) FILTER(5,3,1,1) FILTER(7,1,2,1) FILTER(1,7,1,2)
        #undef FILTER
    }
#endif
    if(op==9 && back) { linear_grad(p[0],p[1],p[2],x,w,dx,dw,db,dy,put); return; }
#endif
    if(op==23) {
        if(p[3]==16) mix_spatial<back,16>(p,x,w,y,dx,dw,dy);
        else mix_spatial<back,32>(p,x,w,y,dx,dw,dy);
    }
    else if(op==24) residual<back>(p,x,w,b,mem+p[3],y,dx,dw,db,grad+p[3],dy);
    else if(op>=20) gate<back>(op,p[0],x,w,b,y,dx,dw,db,dy,mask);
    else if(op<=4) spatial<back>(op,x,w,y,dx,dw,dy,p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10],put);
    else if(op<=8) norm<back>(op,x,w,b,y,dx,dw,db,dy,p[0],p[1],p[2],p[3],p[4],op==6?1e-6f:op==8?1e-3f:1e-5f);
    else if(op==9) dense<back>(x,w,b,y,dx,dw,db,dy,p[0],p[1],p[2]);
    else misc<back>(op,p,x,w,y,dx,dw,dy,mask);
}

#ifdef PROFILE
#define STAMP(i) if (grid.thread_rank()==0) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); reinterpret_cast<unsigned long long*>(state+2*np+34)[i]=t; }
#else
#define STAMP(i)
#endif

// mode 0 = logits, 1 = through backward, 2 = AdamW, 3 = Muon + AdamW.
// A positive cut lets a diagnostic run stop after a given forward instruction.
template<bool training>
__global__ __launch_bounds__(256,training?2:3) void mega(const int* cfg, const int* tape, const int* meta, float* mem, float* grad,
                     float* state, int mode, int cut, float lr) {
    auto grid=cg::this_grid();
    int n=cut>0?cut:cfg[1], np=cfg[2];
    STAMP(0)
    for(int i=0;i<n;i++) {
        const int* code=tape+16*i;
        if(i+1<n && (code[0]&255)==9 && code[6]==7 && code[7]==8 && code[3]<0 &&
           (code[16]&255)==5 && code[17]==code[4]) {
            STAMP(i+1)
            fine_projection<training>(code,mem);
            ++i;
        } else instruction<false>(code,mem,grad,nullptr,false,state+2*np+2);
        grid.sync();
        STAMP(i+1)
    }
    if constexpr(training) {
        float* loss=state+2*np;
        EACH(i,cfg[11]) grad[i]=0;
        // loss[2:18] is reused by group norm. Keep component totals outside it.
        if(grid.thread_rank()==0) { *loss=loss[18]=loss[19]=0; if(mode>=2) loss[1]+=1; }
        grid.sync();
        STAMP(n+1)
        for(int i=0;i<2;i++) {
            loss_head(mem+cfg[7+i],mem+cfg[9+i],grad+cfg[13+i],loss+2,loss,cfg[4],cfg[5],cfg[6],i?.9f:.7f);
            grid.sync();
        }
        STAMP(n+2)
        for(int i=n-1;i>=0;i--) {
            instruction<true>(tape+16*i,mem,grad,cfg+16+4*i,cfg[12],loss+2);
            grid.sync();
            STAMP(2*n+2-i)
        }
        if(mode>=2) update(mem,grad,state,state+np,meta,cfg[3],int(loss[1]),lr,mode==3);
    }
}

#if defined(BASELINE) || defined(UNTILED)
#error Historical kernels require their original gradient layout (see PROTOCOL.tr.md)
#endif
extern "C" int wide_mixer() { return 1; }
extern "C" int packed_gradients() { return 1; }
extern "C" int launch(const int* cfg,const int* tape,const int* meta,float* mem,float* grad,
                      float* state,int mode,int cut,float lr,cudaStream_t stream,int* blocks) {
    const void* kernel = mode ? (const void*)mega<true> : (const void*)mega<false>;
    int device,sm,active,coop;
    #define TRY(call) do { cudaError_t e=(call); if(e!=cudaSuccess) return (int)e; } while(0)
    TRY(cudaGetDevice(&device));
    TRY(cudaDeviceGetAttribute(&coop,cudaDevAttrCooperativeLaunch,device));
    if(!coop) return cudaErrorNotSupported;
    TRY(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,device));
    TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,256,0));
    *blocks=active*sm;
    void* args[]={&cfg,&tape,&meta,&mem,&grad,&state,&mode,&cut,&lr};
    return cudaLaunchCooperativeKernel(kernel,dim3(*blocks),dim3(256),args,0,stream);
}
extern "C" const char* error_text(int err) { return cudaGetErrorString((cudaError_t)err); }
