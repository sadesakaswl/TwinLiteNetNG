#pragma once

// FP32 NHWC normalization ops for the cooperative persistent model kernel.
// op 5: per-pixel RMSNorm + bias + SiLU
// op 6: per-pixel RMSNorm (scale only, no bias/activation)
// op 7: per-pixel LayerNorm + bias + SiLU
// op 8: per-sample GroupNorm (H*W and C/groups) + per-channel bias + SiLU
// Back=false writes y. Back=true accumulates into dx, dweight, dbias (using
// the pre-computed dy gradient) and recomputes the normalization statistics.

static constexpr int MEGA_NORM_SMEM_MAX = 1024;

__device__ __forceinline__ void mega_norm_reduce2(float& a, float& b, float* sh) {
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a += __shfl_down_sync(mask, a, off);
        b += __shfl_down_sync(mask, b, off);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        sh[warp] = a;
        sh[32 + warp] = b;
    }
    __syncthreads();
    if (warp == 0) {
        a = (threadIdx.x < nwarps) ? sh[threadIdx.x] : 0.0f;
        b = (threadIdx.x < nwarps) ? sh[32 + threadIdx.x] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(mask, a, off);
            b += __shfl_down_sync(mask, b, off);
        }
        if (threadIdx.x == 0) {
            sh[0] = a;
            sh[32] = b;
        }
    }
    __syncthreads();
    a = sh[0];
    b = sh[32];
    __syncthreads();
}

template <bool Back>
__device__ __noinline__ void norm(int op, float* x, float* weight, float* bias, float* y,
                                  float* dx, float* dweight, float* dbias, float* dy,
                                  int B, int H, int W, int C, int groups, float eps) {
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    __shared__ float red[64];
    __shared__ float sdw[MEGA_NORM_SMEM_MAX];
    __shared__ float sdb[MEGA_NORM_SMEM_MAX];

    if (op == 5 || op == 6 || op == 7) {
        const long long npix = (long long)B * H * W;
        if (npix <= 0 || C <= 0) return;
        const bool use_shared = Back && (C <= MEGA_NORM_SMEM_MAX);
        if (use_shared) {
            for (int c = tid; c < C; c += bdim) {
                sdw[c] = 0.0f;
                sdb[c] = 0.0f;
            }
            __syncthreads();
        }

        const float invC = 1.0f / (float)C;
        bool any = false;
        for (long long p = (long long)blockIdx.x; p < npix; p += (long long)gridDim.x) {
            any = true;
            const long long base = p * (long long)C;

            float mean = 0.0f;
            float inv = 0.0f;
            if (op == 7) {
                float s = 0.0f;
                for (int c = tid; c < C; c += bdim) {
                    s += x[base + c];
                }
                float dummy = 0.0f;
                mega_norm_reduce2(s, dummy, red);
                mean = s * invC;

                float v = 0.0f;
                for (int c = tid; c < C; c += bdim) {
                    const float d = x[base + c] - mean;
                    v += d * d;
                }
                mega_norm_reduce2(v, dummy, red);
                inv = rsqrtf(v * invC + eps);
            } else {
                float ss = 0.0f;
                for (int c = tid; c < C; c += bdim) {
                    const float xv = x[base + c];
                    ss += xv * xv;
                }
                float dummy = 0.0f;
                mega_norm_reduce2(ss, dummy, red);
                inv = rsqrtf(ss * invC + eps);
            }

            if (!Back) {
                for (int c = tid; c < C; c += bdim) {
                    const float xv = x[base + c];
                    const float xh = (op == 7) ? (xv - mean) * inv : xv * inv;
                    float z = xh * weight[c];
                    if (op != 6) z += bias[c];
                    if (op != 6) {
                        const float sg = 1.0f / (1.0f + expf(-z));
                        y[base + c] = z * sg;
                    } else {
                        y[base + c] = z;
                    }
                }
            } else {
                float sum_du = 0.0f;
                float sum_dux = 0.0f;
                for (int c = tid; c < C; c += bdim) {
                    const float xv = x[base + c];
                    const float xh = (op == 7) ? (xv - mean) * inv : xv * inv;
                    float z = xh * weight[c];
                    if (op != 6) z += bias[c];
                    const float g = dy[base + c];
                    float dz;
                    if (op == 6) {
                        dz = g;
                    } else {
                        const float sg = 1.0f / (1.0f + expf(-z));
                        dz = g * sg * (1.0f + z * (1.0f - sg));
                    }
                    const float du = dz * weight[c];
                    if (op == 7) sum_du += du;
                    sum_dux += du * xh;
                    if (use_shared) {
                        sdw[c] += dz * xh;
                        if (op != 6) sdb[c] += dz;
                    } else {
                        atomicAdd(&dweight[c], dz * xh);
                        if (op != 6) atomicAdd(&dbias[c], dz);
                    }
                }
                float dummy = 0.0f;
                if (op == 7) {
                    mega_norm_reduce2(sum_du, sum_dux, red);
                } else {
                    mega_norm_reduce2(sum_dux, dummy, red);
                }

                for (int c = tid; c < C; c += bdim) {
                    const float xv = x[base + c];
                    const float xh = (op == 7) ? (xv - mean) * inv : xv * inv;
                    float z = xh * weight[c];
                    if (op != 6) z += bias[c];
                    const float g = dy[base + c];
                    float dz;
                    if (op == 6) {
                        dz = g;
                    } else {
                        const float sg = 1.0f / (1.0f + expf(-z));
                        dz = g * sg * (1.0f + z * (1.0f - sg));
                    }
                    const float du = dz * weight[c];
                    float dxv;
                    if (op == 7) {
                        dxv = inv * invC * ((float)C * du - sum_du - xh * sum_dux);
                    } else {
                        dxv = inv * (du - xh * sum_dux * invC);
                    }
                    dx[base + c] += dxv;
                }
            }
        }

        if (Back && use_shared && any) {
            for (int c = tid; c < C; c += bdim) {
                if (sdw[c] != 0.0f) atomicAdd(&dweight[c], sdw[c]);
                if (op != 6 && sdb[c] != 0.0f) atomicAdd(&dbias[c], sdb[c]);
            }
        }
        return;
    }

    if (op != 8) return;

    const long long HW = (long long)H * W;
    const int cg = C / groups;
    if (HW <= 0 || cg <= 0 || groups <= 0 || B <= 0) return;
    const long long M = HW * (long long)cg;
    const long long ngrp = (long long)B * groups;
    const float invM = 1.0f / (float)M;
    const bool use_shared = Back && (C <= MEGA_NORM_SMEM_MAX);
    if (use_shared) {
        for (int c = tid; c < C; c += bdim) {
            sdw[c] = 0.0f;
            sdb[c] = 0.0f;
        }
        __syncthreads();
    }

    const int qstep = bdim / cg;
    const int rstep = bdim % cg;
    bool any = false;

    for (long long gi = (long long)blockIdx.x; gi < ngrp; gi += (long long)gridDim.x) {
        any = true;
        const int b = (int)(gi / groups);
        const int g = (int)(gi - (long long)b * groups);
        const int c0 = g * cg;
        const long long bbase = (long long)b * HW * C;

        float ssum = 0.0f;
        {
            long long s = (long long)tid / cg;
            int cl = tid % cg;
            for (long long idx = tid; idx < M; idx += bdim) {
                ssum += x[bbase + s * C + c0 + cl];
                int nc = cl + rstep;
                const int carry = (nc >= cg);
                if (carry) nc -= cg;
                cl = nc;
                s += qstep + carry;
            }
        }
        float dummy = 0.0f;
        mega_norm_reduce2(ssum, dummy, red);
        const float mean = ssum * invM;

        float vsum = 0.0f;
        {
            long long s = (long long)tid / cg;
            int cl = tid % cg;
            for (long long idx = tid; idx < M; idx += bdim) {
                const float d = x[bbase + s * C + c0 + cl] - mean;
                vsum += d * d;
                int nc = cl + rstep;
                const int carry = (nc >= cg);
                if (carry) nc -= cg;
                cl = nc;
                s += qstep + carry;
            }
        }
        mega_norm_reduce2(vsum, dummy, red);
        const float inv = rsqrtf(vsum * invM + eps);

        if (!Back) {
            long long s = (long long)tid / cg;
            int cl = tid % cg;
            for (long long idx = tid; idx < M; idx += bdim) {
                const int c = c0 + cl;
                const long long off = bbase + s * C + c;
                const float xh = (x[off] - mean) * inv;
                const float z = xh * weight[c] + bias[c];
                const float sg = 1.0f / (1.0f + expf(-z));
                y[off] = z * sg;
                int nc = cl + rstep;
                const int carry = (nc >= cg);
                if (carry) nc -= cg;
                cl = nc;
                s += qstep + carry;
            }
        } else {
            float sum_du = 0.0f;
            float sum_dux = 0.0f;
            {
                long long s = (long long)tid / cg;
                int cl = tid % cg;
                for (long long idx = tid; idx < M; idx += bdim) {
                    const int c = c0 + cl;
                    const long long off = bbase + s * C + c;
                    const float xh = (x[off] - mean) * inv;
                    const float z = xh * weight[c] + bias[c];
                    const float sg = 1.0f / (1.0f + expf(-z));
                    const float dz = dy[off] * sg * (1.0f + z * (1.0f - sg));
                    const float du = dz * weight[c];
                    sum_du += du;
                    sum_dux += du * xh;
                    if (use_shared) {
                        atomicAdd(&sdw[c], dz * xh);
                        atomicAdd(&sdb[c], dz);
                    } else {
                        atomicAdd(&dweight[c], dz * xh);
                        atomicAdd(&dbias[c], dz);
                    }
                    int nc = cl + rstep;
                    const int carry = (nc >= cg);
                    if (carry) nc -= cg;
                    cl = nc;
                    s += qstep + carry;
                }
            }
            mega_norm_reduce2(sum_du, sum_dux, red);

            long long s = (long long)tid / cg;
            int cl = tid % cg;
            for (long long idx = tid; idx < M; idx += bdim) {
                const int c = c0 + cl;
                const long long off = bbase + s * C + c;
                const float xh = (x[off] - mean) * inv;
                const float z = xh * weight[c] + bias[c];
                const float sg = 1.0f / (1.0f + expf(-z));
                const float dz = dy[off] * sg * (1.0f + z * (1.0f - sg));
                const float du = dz * weight[c];
                const float dxv = inv * invM * ((float)M * du - sum_du - xh * sum_dux);
                dx[off] += dxv;
                int nc = cl + rstep;
                const int carry = (nc >= cg);
                if (carry) nc -= cg;
                cl = nc;
                s += qstep + carry;
            }
        }
    }

    if (Back && use_shared && any) {
        __syncthreads();
        for (int c = tid; c < C; c += bdim) {
            if (sdw[c] != 0.0f) atomicAdd(&dweight[c], sdw[c]);
            if (sdb[c] != 0.0f) atomicAdd(&dbias[c], sdb[c]);
        }
    }
}
