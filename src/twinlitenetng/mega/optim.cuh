#pragma once
#include <cuda_bf16.h>

// Grid-wide persistent optimizer update.
// ABI: called by the whole grid with blockDim.x == 256.
// Each block owns tensors t = blockIdx.x, blockIdx.x + gridDim.x, ...
// meta rows are [offset, rows, cols, muon_flag] and every tensor has
// rows*cols contiguous FP32 elements starting at params/grads/m/v + offset.
// grads are read-only. Atomics/grid sync are not needed.
__device__ __noinline__ void update(float* params, float* grads, float* m,
                                    float* v, const int* meta, int count,
                                    int step, float lr, bool use_muon) {
    // Same bounds as the full FP32 variant; validated by runtime.py.
    constexpr int kMaxDim = 35;
    constexpr int kMaxElems = kMaxDim*kMaxDim;
    __shared__ __nv_bfloat16 sX0[kMaxElems];
    __shared__ __nv_bfloat16 sX1[kMaxElems];
    __shared__ __nv_bfloat16 sG[kMaxDim * kMaxDim];
    __shared__ __nv_bfloat16 sY[kMaxDim * kMaxDim];
    __shared__ float sReduce[256];

    const int tid = threadIdx.x;
    const int nthr = blockDim.x;
    constexpr float kWeightDecay = 0.0005f;

    for (int t = blockIdx.x; t < count; t += gridDim.x) {
        const int meta_base = t * 4;
        const int offset = meta[meta_base + 0];
        const int rows = meta[meta_base + 1];
        const int cols = meta[meta_base + 2];
        const int flag = meta[meta_base + 3];
        const int n = rows * cols;

        if (n > 0) {
            if (flag == 1 && use_muon) {
                // torch.optim.Muon single-tensor path:
                // momentum 0.95 + Nesterov, weight decay 0.0005,
                // adjust_lr_fn="match_rms_adamw", 5 Newton-Schulz steps,
                // bf16-equivalent rounding with FP32 accumulation.
                const bool transposed = rows > cols;
                const int r = transposed ? cols : rows;  // r <= 35
                const int c = transposed ? rows : cols;  // c = max(rows, cols)

                // Momentum buffer update + Nesterov update, cast to bf16,
                // and work-matrix Frobenius norm (all while orientation is
                // transposed so the NS work matrix is r x c).
                float local_sum = 0.0f;
                for (int k = tid; k < n; k += nthr) {
                    const int i = k / c;
                    const int j = k - i * c;
                    const int oi = transposed ? (j * cols + i) : (i * cols + j);
                    const int idx = offset + oi;

                    const float g = grads[idx];
                    const float old_m = m[idx];
                    const float new_m = old_m + 0.05f * (g - old_m);
                    m[idx] = new_m;

                    // torch.lerp switches to its end-based form for weights >= 0.5.
                    const float upd = new_m - (1.f - 0.95f) * (new_m - g);
                    const __nv_bfloat16 xb = __float2bfloat16_rn(upd);
                    sX0[k] = xb;
                    const float xf = __bfloat162float(xb);
                    local_sum += xf * xf;
                }

                sReduce[tid] = local_sum;
                __syncthreads();
                for (int s = nthr >> 1; s > 0; s >>= 1) {
                    if (tid < s) sReduce[tid] += sReduce[tid + s];
                    __syncthreads();
                }

                // torch norm() on bf16 returns a bf16 result; clamp(min=eps)
                // is also done in the bf16 domain.
                float norm_f = __bfloat162float(__float2bfloat16_rn(sqrtf(sReduce[0])));
                const float eps_bf16 = __bfloat162float(__float2bfloat16_rn(1e-7f));
                if (norm_f < eps_bf16) norm_f = eps_bf16;

                for (int k = tid; k < n; k += nthr) {
                    const float xf = __bfloat162float(sX0[k]);
                    sX0[k] = __float2bfloat16_rn(xf / norm_f);
                }
                __syncthreads();

                __nv_bfloat16* cur = sX0;
                __nv_bfloat16* nxt = sX1;
                const int rr = r * r;
                for (int iter = 0; iter < 5; ++iter) {
                    // G = X @ X^T : r x r
                    for (int idx = tid; idx < rr; idx += nthr) {
                        const int i = idx / r;
                        const int j = idx - i * r;
                        float acc = 0.0f;
                        const int ri = i * c;
                        const int rj = j * c;
                        for (int l = 0; l < c; ++l) {
                            acc += __bfloat162float(cur[ri + l]) *
                                   __bfloat162float(cur[rj + l]);
                        }
                        sG[idx] = __float2bfloat16_rn(acc);
                    }
                    __syncthreads();

                    // Y = b*G + c*G@G : r x r
                    for (int idx = tid; idx < rr; idx += nthr) {
                        const int i = idx / r;
                        const int j = idx - i * r;
                        float acc = 0.0f;
                        const int ri = i * r;
                        for (int l = 0; l < r; ++l) {
                            acc += __bfloat162float(sG[ri + l]) *
                                   __bfloat162float(sG[l * r + j]);
                        }
                        const float val = -4.7750f * __bfloat162float(sG[idx]) +
                                          2.0315f * acc;
                        sY[idx] = __float2bfloat16_rn(val);
                    }
                    __syncthreads();

                    // X_next = a*X + Y@X : r x c
                    for (int k = tid; k < n; k += nthr) {
                        const int i = k / c;
                        const int j = k - i * c;
                        float acc = 0.0f;
                        const int yi = i * r;
                        for (int l = 0; l < r; ++l) {
                            acc += __bfloat162float(sY[yi + l]) *
                                   __bfloat162float(cur[l * c + j]);
                        }
                        const float val = 3.4445f * __bfloat162float(cur[k]) + acc;
                        nxt[k] = __float2bfloat16_rn(val);
                    }
                    __syncthreads();

                    __nv_bfloat16* tmp = cur;
                    cur = nxt;
                    nxt = tmp;
                }

                const float wd_scale = 1.0f - lr * kWeightDecay;
                const float adjusted_lr = lr * (0.2f * sqrtf(static_cast<float>(c)));
                for (int k = tid; k < n; k += nthr) {
                    const int i = k / c;
                    const int j = k - i * c;
                    const int oi = transposed ? (j * cols + i) : (i * cols + j);
                    const int idx = offset + oi;
                    const float u = __bfloat162float(cur[k]);
                    float p = params[idx] * wd_scale;
                    p -= adjusted_lr * u;
                    params[idx] = p;
                }
            } else {
                // torch AdamW: betas 0.9/0.999, eps 1e-8, wd 0.0005.
                constexpr float beta1 = 0.9f;
                constexpr float beta2 = 0.999f;
                constexpr float one_minus_beta1 = 0.1f;
                constexpr float one_minus_beta2 = 0.001f;
                constexpr float eps = 1e-8f;

                const float bc1 = 1.0f - powf(beta1, static_cast<float>(step));
                const float bc2 = 1.0f - powf(beta2, static_cast<float>(step));
                const float step_size = lr / bc1;
                const float bc2_sqrt = sqrtf(bc2);
                const float wd_scale = 1.0f - lr * kWeightDecay;

                for (int i = tid; i < n; i += nthr) {
                    const int idx = offset + i;
                    const float g = grads[idx];

                    float mi = m[idx];
                    mi += one_minus_beta1 * (g - mi);
                    m[idx] = mi;

                    float vi = v[idx] * beta2 + one_minus_beta2 * g * g;
                    v[idx] = vi;

                    const float denom = sqrtf(vi) / bc2_sqrt + eps;
                    float p = params[idx] * wd_scale;
                    p -= step_size * (mi / denom);
                    params[idx] = p;
                }
            }
        }
        __syncthreads();
    }
}
