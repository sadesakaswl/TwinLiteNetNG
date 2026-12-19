#pragma once

// Grid-wide persistent optimizer update (fully FP32 Muon, no BF16/TF32).
// ABI: called by the whole grid with blockDim.x == 256.
// Each block owns tensors t = blockIdx.x, blockIdx.x + gridDim.x, ...
// meta rows are [offset, rows, cols, muon_flag] and every tensor has
// rows*cols contiguous FP32 elements starting at params/grads/m/v + offset.
// grads are read-only. Atomics/grid sync are not needed.
__device__ __noinline__ void update(float* params, float* grads, float* m,
                                    float* v, const int* meta, int count,
                                    int step, float lr, bool use_muon) {
    // Actual Wide-8 Nano bounds: rows*cols <= 35*35 and min(rows, cols) <= 35.
    // Shared footprint: sX + sG/sY + sTmp = 3 * 1225 * 4 = 14700 bytes,
    // plus 8 warp-reduction floats (32 bytes): 14732 bytes (~14.39 KiB).
    constexpr int kMaxDim = 35;
    constexpr int kMaxElems = kMaxDim * kMaxDim;  // 1225
    __shared__ float sX[kMaxElems];
    __shared__ float sG[kMaxElems];    // G = X@X^T, then Y in-place
    __shared__ float sTmp[kMaxElems];  // G@G, then X_next = a*X + Y@X
    __shared__ float sReduce[8];       // one partial per warp (256 threads)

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
                // all arithmetic in FP32 (no BF16 rounding, no TF32).
                const bool transposed = rows > cols;
                const int r = transposed ? cols : rows;  // r <= 35
                const int c = transposed ? rows : cols;  // c = max(rows, cols)
                if (r <= 0 || c <= 0 || r > kMaxDim || n > kMaxElems) {
                    __trap();  // reject unsupported dimensions explicitly
                }

                // Momentum buffer update + Nesterov update and work-matrix
                // Frobenius norm in the transposed (r x c) orientation.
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

                    const float upd = g + 0.95f * (new_m - g);
                    sX[k] = upd;
                    local_sum += upd * upd;
                }

                // Warp reduction of the Frobenius norm, then 8-warp reduction.
                for (int off = 16; off > 0; off >>= 1) {
                    local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
                }
                if ((tid & 31) == 0) sReduce[tid >> 5] = local_sum;
                __syncthreads();
                if (tid < 32) {
                    const int warps = nthr >> 5;
                    float wsum = (tid < warps) ? sReduce[tid] : 0.0f;
                    for (int off = 16; off > 0; off >>= 1) {
                        wsum += __shfl_down_sync(0xffffffffu, wsum, off);
                    }
                    if (tid == 0) sReduce[0] = wsum;
                }
                __syncthreads();

                float norm_f = sqrtf(sReduce[0]);
                constexpr float kEps = 1e-7f;
                if (norm_f < kEps) norm_f = kEps;

                for (int k = tid; k < n; k += nthr) {
                    sX[k] /= norm_f;
                }
                __syncthreads();

                float* cur = sX;
                float* nxt = sTmp;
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
                            acc += cur[ri + l] * cur[rj + l];
                        }
                        sG[idx] = acc;
                    }
                    __syncthreads();

                    // Temp = G @ G : r x r
                    for (int idx = tid; idx < rr; idx += nthr) {
                        const int i = idx / r;
                        const int j = idx - i * r;
                        float acc = 0.0f;
                        const int ri = i * r;
                        for (int l = 0; l < r; ++l) {
                            acc += sG[ri + l] * sG[l * r + j];
                        }
                        // cur alternates between sX and sTmp. Only nxt is free.
                        nxt[idx] = acc;
                    }
                    __syncthreads();

                    // Y = b*G + c*G@G in place in sG.
                    for (int idx = tid; idx < rr; idx += nthr) {
                        sG[idx] = -4.7750f * sG[idx] + 2.0315f * nxt[idx];
                    }
                    __syncthreads();

                    // X_next = a*X + Y@X : r x c into temp.
                    for (int k = tid; k < n; k += nthr) {
                        const int i = k / c;
                        const int j = k - i * c;
                        float acc = 0.0f;
                        const int yi = i * r;
                        for (int l = 0; l < r; ++l) {
                            acc += sG[yi + l] * cur[l * c + j];
                        }
                        nxt[k] = 3.4445f * cur[k] + acc;
                    }
                    __syncthreads();

                    float* tmp = cur;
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
                    float p = params[idx] * wd_scale;
                    p -= adjusted_lr * cur[k];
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
