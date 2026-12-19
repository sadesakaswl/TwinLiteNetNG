#pragma once

// FP32 dense (torch.nn.Linear) forward / backward for a persistent kernel.
// Forward : y[n,k] = bias[k] + sum_c x[n,c] * w[k,c]
// Backward: dx[n,c] += sum_k dy[n,k] * w[k,c]
//           dw[k,c] += sum_n dy[n,k] * x[n,c]
//           dbias[k] += sum_n dy[n,k]
// No grid synchronization and no launches: every block works independently and
// weight/bias gradients are block-reduced before one atomicAdd per element.

template <bool Back>
__device__ __noinline__ void dense(float* x, float* w, float* bias, float* y,
                                   float* dx, float* dw, float* dbias, float* dy,
                                   int N, int C, int K) {
    if constexpr (!Back) {
        const long long total = (long long)N * K;
        const long long stride = (long long)gridDim.x * blockDim.x;
        for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
             idx < total; idx += stride) {
            const int n = (int)(idx / K);
            const int k = (int)(idx - (long long)n * K);
            const float* xr = x + (long long)n * C;
            const float* wr = w + (long long)k * C;
            float acc = (bias != nullptr) ? bias[k] : 0.0f;
            #pragma unroll 4
            for (int c = 0; c < C; ++c) {
                acc = fmaf(xr[c], wr[c], acc);
            }
            y[idx] = acc;
        }
        return;
    } else {
        constexpr int MAX_CK = 64;
        constexpr int MAX_TILE = 4;
        constexpr int MAX_Q = (MAX_CK * MAX_CK + 255) / 256;  // 16
        __shared__ float sh_x[MAX_TILE * MAX_CK];
        __shared__ float sh_dy[MAX_TILE * MAX_CK];

        const int tid = threadIdx.x;

        if (C <= MAX_CK && K <= MAX_CK) {
            const int tile = (N < 256) ? 1 : MAX_TILE;
            if (blockIdx.x * tile >= N) return;

            const int KC = K * C;
            const int Q = (KC + 255) >> 8;  // blockDim.x == 256
            float acc[MAX_Q];
            #pragma unroll
            for (int q = 0; q < MAX_Q; ++q) acc[q] = 0.0f;

            float bacc = 0.0f;
            const bool do_bias = (dbias != nullptr && tid < K);

            for (int tbase = blockIdx.x * tile; tbase < N;
                 tbase += gridDim.x * tile) {
                const int rows = (tbase + tile <= N) ? tile : (N - tbase);

                const int nx = rows * C;
                for (int i = tid; i < nx; i += blockDim.x) {
                    const int r = i / C;
                    const int c = i - r * C;
                    sh_x[r * MAX_CK + c] =
                        x[(long long)(tbase + r) * C + c];
                }
                const int ny = rows * K;
                for (int i = tid; i < ny; i += blockDim.x) {
                    const int r = i / K;
                    const int k = i - r * K;
                    sh_dy[r * MAX_CK + k] =
                        dy[(long long)(tbase + r) * K + k];
                }
                __syncthreads();

                // Weight gradients: each thread owns a fixed set of (k,c)
                // elements and reduces over this block's tile rows.
                for (int q = 0; q < Q; ++q) {
                    const int j = tid + q * 256;
                    if (j < KC) {
                        const int k = j / C;
                        const int c = j - k * C;
                        float s = 0.0f;
                        for (int r = 0; r < rows; ++r) {
                            s = fmaf(sh_dy[r * MAX_CK + k],
                                     sh_x[r * MAX_CK + c], s);
                        }
                        acc[q] += s;
                    }
                }

                // Bias gradient: one thread per k, reduced over tile rows.
                if (do_bias) {
                    for (int r = 0; r < rows; ++r) {
                        bacc += sh_dy[r * MAX_CK + tid];
                    }
                }

                // Input gradient: one thread per (row, c), reduce over k.
                const int ndx = rows * C;
                for (int i = tid; i < ndx; i += blockDim.x) {
                    const int r = i / C;
                    const int c = i - r * C;
                    const float* dyr = sh_dy + r * MAX_CK;
                    float s = 0.0f;
                    #pragma unroll 4
                    for (int k = 0; k < K; ++k) {
                        s = fmaf(dyr[k], w[(long long)k * C + c], s);
                    }
                    dx[(long long)(tbase + r) * C + c] += s;
                }
                __syncthreads();
            }

            for (int q = 0; q < Q; ++q) {
                const int j = tid + q * 256;
                if (j < KC) atomicAdd(dw + j, acc[q]);
            }
            if (do_bias) atomicAdd(dbias + tid, bacc);
        } else {
            // Fallback for unusually large C/K (outside the optimized sizes).
            // Input gradient, grid-stride over all (n,c).
            const long long total_dx = (long long)N * C;
            const long long gstride = (long long)gridDim.x * blockDim.x;
            for (long long idx = (long long)blockIdx.x * blockDim.x + tid;
                 idx < total_dx; idx += gstride) {
                const int n = (int)(idx / C);
                const int c = (int)(idx - (long long)n * C);
                const float* dyr = dy + (long long)n * K;
                float s = 0.0f;
                for (int k = 0; k < K; ++k) {
                    s = fmaf(dyr[k], w[(long long)k * C + c], s);
                }
                dx[idx] += s;
            }

            // Weight gradients: block-partitioned rows, one atomic per (block,elem).
            const int KC = K * C;
            for (int j = tid; j < KC; j += blockDim.x) {
                const int k = j / C;
                const int c = j - k * C;
                float s = 0.0f;
                for (int n = blockIdx.x; n < N; n += gridDim.x) {
                    s = fmaf(dy[(long long)n * K + k],
                             x[(long long)n * C + c], s);
                }
                atomicAdd(dw + j, s);
            }

            if (dbias != nullptr) {
                for (int k = tid; k < K; k += blockDim.x) {
                    float s = 0.0f;
                    for (int n = blockIdx.x; n < N; n += gridDim.x) {
                        s += dy[(long long)n * K + k];
                    }
                    atomicAdd(dbias + k, s);
                }
            }
        }
    }
}
