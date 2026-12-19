#pragma once

#include <cuda_runtime.h>

// Specialized FP32 stem convolution:
//   x: [B, 384, 640, 3] NHWC
//   w: [4, 3, 3, 3] OIHW (PyTorch layout)
//   y: [B, 192, 320, 4] NHWC
//   stride=2, pad=1, 3x3, no bias.
//
// Back=false: one thread per output pixel, writes y as float4.
// Back=true:  accumulates dw only (dx is intentionally untouched).
//             Each thread owns one output pixel and keeps 27 register
//             accumulators for one output channel; the four output channels
//             are processed as four grid-stride passes. Partial sums are
//             warp-reduced once at the end, then reduced per block in shared
//             memory before one atomicAdd per weight per block.

namespace mega_stem_detail {
constexpr int kHin  = 384;
constexpr int kWin  = 640;
constexpr int kCin  = 3;
constexpr int kHout = 192;
constexpr int kWout = 320;
constexpr int kCout = 4;
constexpr int kPixPerImage = kHout * kWout;   // 61440
constexpr int kInRowStride = kWin * kCin;     // 1920 floats
constexpr int kWeights = kCout * kCin * 9;    // 108
}  // namespace mega_stem_detail

template <bool back>
__device__ __noinline__ void stem(int B, float* x, float* w, float* y,
                                  float* dx, float* dw, float* dy) {
    using namespace mega_stem_detail;

    if (B <= 0) return;

    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int total = B * kPixPerImage;
    const int stride = gridDim.x * bdim;
    const int first = blockIdx.x * bdim + tid;

    if (back) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int nwarps = bdim >> 5;

        // [output channel][warp][i*9 + ky*3 + kx]
        __shared__ float spart[kCout][8][27];

        #pragma unroll 1
        for (int oc = 0; oc < kCout; ++oc) {
            float acc[27];
            #pragma unroll
            for (int i = 0; i < 27; ++i) acc[i] = 0.0f;

            for (int p = first; p < total; p += stride) {
                const int b = p / kPixPerImage;
                const int rem = p - b * kPixPerImage;
                const int oy = rem / kWout;
                const int ox = rem - oy * kWout;
                const float g = dy[(long long)p * kCout + oc];

                if (oy > 0 && ox > 0) {
                    // Right/bottom padding of this exact shape is always in
                    // bounds; only top row and left column need checks.
                    const long long base =
                        (((long long)b * kHin + (oy * 2 - 1)) * kWin +
                         (ox * 2 - 1)) * kCin;
                    const float* xp = x + base;

                    #pragma unroll
                    for (int ky = 0; ky < 3; ++ky) {
                        #pragma unroll
                        for (int kx = 0; kx < 3; ++kx) {
                            const int q = ky * 3 + kx;
                            const float* qp = xp + ky * kInRowStride + kx * kCin;
                            acc[q]      = fmaf(g, qp[0], acc[q]);
                            acc[9 + q]  = fmaf(g, qp[1], acc[9 + q]);
                            acc[18 + q] = fmaf(g, qp[2], acc[18 + q]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int ky = 0; ky < 3; ++ky) {
                        const int iy = oy * 2 + ky - 1;
                        if (iy < 0 || iy >= kHin) continue;
                        #pragma unroll
                        for (int kx = 0; kx < 3; ++kx) {
                            const int ix = ox * 2 + kx - 1;
                            if (ix < 0 || ix >= kWin) continue;
                            const int q = ky * 3 + kx;
                            const float* qp =
                                x + (((long long)b * kHin + iy) * kWin + ix) * kCin;
                            acc[q]      = fmaf(g, qp[0], acc[q]);
                            acc[9 + q]  = fmaf(g, qp[1], acc[9 + q]);
                            acc[18 + q] = fmaf(g, qp[2], acc[18 + q]);
                        }
                    }
                }
            }

            // Warp-reduce the 27 per-thread weight partials once.
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                #pragma unroll
                for (int i = 0; i < 27; ++i) {
                    acc[i] += __shfl_down_sync(0xffffffffu, acc[i], off);
                }
            }
            if (lane == 0) {
                #pragma unroll
                for (int i = 0; i < 27; ++i) spart[oc][warp][i] = acc[i];
            }
        }

        __syncthreads();
        if (tid < kWeights) {
            const int oc = tid / 27;
            const int i = tid - oc * 27;
            float s = 0.0f;
            for (int wp = 0; wp < nwarps; ++wp) s += spart[oc][wp][i];
            if (s != 0.0f) atomicAdd(&dw[tid], s);
        }
        return;
    }

    // Forward: cache the 108 weights in shared memory, one thread per pixel.
    // Avoid hoisting all 108 coefficients into registers for the entire grid.
    __shared__ volatile float sw[kWeights];
    if (tid < kWeights) sw[tid] = w[tid];
    __syncthreads();

    float4* __restrict__ y4 = reinterpret_cast<float4*>(y);
    for (int p = first; p < total; p += stride) {
        const int b = p / kPixPerImage;
        const int rem = p - b * kPixPerImage;
        const int oy = rem / kWout;
        const int ox = rem - oy * kWout;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        if (oy > 0 && ox > 0) {
            const long long base =
                (((long long)b * kHin + (oy * 2 - 1)) * kWin +
                 (ox * 2 - 1)) * kCin;
            const float* xp = x + base;

            #pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
                #pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    const int q = ky * 3 + kx;
                    const float* qp = xp + ky * kInRowStride + kx * kCin;
                    const float x0 = qp[0];
                    const float x1 = qp[1];
                    const float x2 = qp[2];
                    const int wi = q;
                    a0 = fmaf(x0, sw[wi],      a0);
                    a1 = fmaf(x0, sw[27 + wi], a1);
                    a2 = fmaf(x0, sw[54 + wi], a2);
                    a3 = fmaf(x0, sw[81 + wi], a3);
                    a0 = fmaf(x1, sw[9 + wi],  a0);
                    a1 = fmaf(x1, sw[36 + wi], a1);
                    a2 = fmaf(x1, sw[63 + wi], a2);
                    a3 = fmaf(x1, sw[90 + wi], a3);
                    a0 = fmaf(x2, sw[18 + wi], a0);
                    a1 = fmaf(x2, sw[45 + wi], a1);
                    a2 = fmaf(x2, sw[72 + wi], a2);
                    a3 = fmaf(x2, sw[99 + wi], a3);
                }
            }
        } else {
            #pragma unroll
            for (int ky = 0; ky < 3; ++ky) {
                const int iy = oy * 2 + ky - 1;
                if (iy < 0 || iy >= kHin) continue;
                #pragma unroll
                for (int kx = 0; kx < 3; ++kx) {
                    const int ix = ox * 2 + kx - 1;
                    if (ix < 0 || ix >= kWin) continue;
                    const int q = ky * 3 + kx;
                    const float* qp =
                        x + (((long long)b * kHin + iy) * kWin + ix) * kCin;
                    const float x0 = qp[0];
                    const float x1 = qp[1];
                    const float x2 = qp[2];
                    const int wi = q;
                    a0 = fmaf(x0, sw[wi],      a0);
                    a1 = fmaf(x0, sw[27 + wi], a1);
                    a2 = fmaf(x0, sw[54 + wi], a2);
                    a3 = fmaf(x0, sw[81 + wi], a3);
                    a0 = fmaf(x1, sw[9 + wi],  a0);
                    a1 = fmaf(x1, sw[36 + wi], a1);
                    a2 = fmaf(x1, sw[63 + wi], a2);
                    a3 = fmaf(x1, sw[90 + wi], a3);
                    a0 = fmaf(x2, sw[18 + wi], a0);
                    a1 = fmaf(x2, sw[45 + wi], a1);
                    a2 = fmaf(x2, sw[72 + wi], a2);
                    a3 = fmaf(x2, sw[99 + wi], a3);
                }
            }
        }

        y4[p] = make_float4(a0, a1, a2, a3);
    }
}
