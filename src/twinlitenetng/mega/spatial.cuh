#pragma once

template<bool Back>
__device__ __noinline__ void spatial(int op, float* x, float* w, float* y,
                                     float* dx, float* dw, float* dy,
                                     int B, int H, int W, int C, int K,
                                     int R, int S, int sh, int sw, int d,
                                     int groups, bool put) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int gstride = gridDim.x * blockDim.x;

    if (op == 1) {
        // Conv2d, NHWC input/output, PyTorch weight [K, C/groups, R, S].
        const int Cpg = C / groups;
        const int Kpg = K / groups;
        const int pad_h = d * ((R - 1) / 2);
        const int pad_w = d * ((S - 1) / 2);
        const int OH = (H + sh - 1) / sh;
        const int OW = (W + sw - 1) / sw;

        if (!Back) {
            const int total = B * OH * OW * K;
            for (int idx = tid; idx < total; idx += gstride) {
                int t = idx;
                const int ok = t % K; t /= K;
                const int ow = t % OW; t /= OW;
                const int oh = t % OH; t /= OH;
                const int b = t;

                const int g = ok / Kpg;
                const int ic0 = g * Cpg;
                const int ih0 = oh * sh - pad_h;
                const int iw0 = ow * sw - pad_w;
                const int w_il_stride = R * S;

                float acc = 0.0f;
                for (int r = 0; r < R; ++r) {
                    const int ih = ih0 + r * d;
                    if (ih < 0 || ih >= H) continue;
                    for (int s = 0; s < S; ++s) {
                        const int iw = iw0 + s * d;
                        if (iw < 0 || iw >= W) continue;
                        const float* xp = x + (((b * H + ih) * W + iw) * C + ic0);
                        const float* wp = w + (((ok * Cpg) * R + r) * S + s);
                        for (int il = 0; il < Cpg; ++il)
                            acc += xp[il] * wp[il * w_il_stride];
                    }
                }
                y[idx] = acc;
            }
        } else {
            // dx: reverse input gather (one thread per input element).
            const int total_x = B * H * W * C;
            for (int idx = tid; idx < total_x; idx += gstride) {
                int t = idx;
                const int ic = t % C; t /= C;
                const int iw = t % W; t /= W;
                const int ih = t % H; t /= H;
                const int b = t;

                const int g = ic / Cpg;
                const int il = ic - g * Cpg;
                const int ok0 = g * Kpg;
                const int ok1 = ok0 + Kpg;
                const int w_ok_stride = Cpg * R * S;

                float acc = 0.0f;
                for (int r = 0; r < R; ++r) {
                    const int nh = ih + pad_h - r * d;
                    if (nh < 0 || (nh % sh) != 0) continue;
                    const int oh = nh / sh;
                    if (oh >= OH) continue;
                    for (int s = 0; s < S; ++s) {
                        const int nw = iw + pad_w - s * d;
                        if (nw < 0 || (nw % sw) != 0) continue;
                        const int ow = nw / sw;
                        if (ow >= OW) continue;
                        const float* dyp = dy + (((b * OH + oh) * OW + ow) * K + ok0);
                        const float* wp = w + (((ok0 * Cpg + il) * R + r) * S + s);
                        for (int ok = ok0; ok < ok1; ++ok, ++dyp, wp += w_ok_stride)
                            acc += *dyp * *wp;
                    }
                }
                dx[idx] += acc;
            }

            // dw: one warp per weight element, warp-reduced, no atomics.
            const int num_w = K * Cpg * R * S;
            const int lane = threadIdx.x & 31;
            const int warps_per_block = blockDim.x >> 5;
            const int warp_id = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
            const int total_warps = gridDim.x * warps_per_block;
            const int HW = H * W;
            const int OHW = OH * OW;

#ifdef BASELINE
            const int splits = 1;
#else
            const int splits = min((B*OHW+255)/256, (total_warps*8+num_w-1)/num_w);
#endif
            for (int task = warp_id; task < num_w*splits; task += total_warps) {
                int wi = task % num_w;
                int wt = wi;
                const int s = wt % S; wt /= S;
                const int r = wt % R; wt /= R;
                const int il = wt % Cpg; wt /= Cpg;
                const int ok = wt;

                const int g = ok / Kpg;
                const int ic = g * Cpg + il;

                float sum = 0.0f;
                for (int b = 0; b < B; ++b) {
                    const float* xb = x + b * HW * C;
                    const float* dyb = dy + b * OHW * K;
                    for (int p = lane + 32*(task/num_w); p < OHW; p += 32*splits) {
                        const int oh = p / OW;
                        const int ow = p - oh * OW;
                        const int ih = oh * sh - pad_h + r * d;
                        const int iw = ow * sw - pad_w + s * d;
                        if (ih >= 0 && ih < H && iw >= 0 && iw < W)
                            sum += xb[(ih * W + iw) * C + ic] * dyb[p * K + ok];
                    }
                }
                for (int off = 16; off > 0; off >>= 1)
                    sum += __shfl_down_sync(0xffffffffu, sum, off);
                if (lane == 0) {
                    if (splits == 1) dw[wi] += sum;
                    else atomicAdd(dw+wi,sum);
                }
            }
        }
    } else if (op == 2) {
        // AvgPool2d 3x3, stride 2, pad 1, count_include_pad=True.
        const int OH = (H + 1) / 2;
        const int OW = (W + 1) / 2;

        if (!Back) {
            const int total = B * OH * OW * K;
            for (int idx = tid; idx < total; idx += gstride) {
                int t = idx;
                const int oc = t % K; t /= K;
                const int ow = t % OW; t /= OW;
                const int oh = t % OH; t /= OH;
                const int b = t;

                float acc = 0.0f;
                if (oc < C) {
                    const int ih0 = oh * 2 - 1;
                    const int iw0 = ow * 2 - 1;
                    for (int kh = 0; kh < 3; ++kh) {
                        const int ih = ih0 + kh;
                        if (ih < 0 || ih >= H) continue;
                        for (int kw = 0; kw < 3; ++kw) {
                            const int iw = iw0 + kw;
                            if (iw < 0 || iw >= W) continue;
                            acc += x[((b * H + ih) * W + iw) * C + oc];
                        }
                    }
                }
                y[idx] = acc / 9.0f;
            }
        } else {
            const int total_x = B * H * W * C;
            for (int idx = tid; idx < total_x; idx += gstride) {
                int t = idx;
                const int ic = t % C; t /= C;
                const int iw = t % W; t /= W;
                const int ih = t % H; t /= H;
                const int b = t;

                float acc = 0.0f;
                if (ic < K) {
                    for (int kh = 0; kh < 3; ++kh) {
                        const int nh = ih + 1 - kh;
                        if (nh < 0 || (nh & 1)) continue;
                        const int oh = nh >> 1;
                        if (oh >= OH) continue;
                        for (int kw = 0; kw < 3; ++kw) {
                            const int nw = iw + 1 - kw;
                            if (nw < 0 || (nw & 1)) continue;
                            const int ow = nw >> 1;
                            if (ow >= OW) continue;
                            acc += dy[((b * OH + oh) * OW + ow) * K + ic];
                        }
                    }
                }
                dx[idx] += acc / 9.0f;
            }
        }
    } else if (op == 3) {
        // Bilinear upsample 2x, align_corners=False.
        const int OH = 2 * H;
        const int OW = 2 * W;

        if (!Back) {
            const int total = B * OH * OW * K;
            for (int idx = tid; idx < total; idx += gstride) {
                int t = idx;
                const int oc = t % K; t /= K;
                const int ow = t % OW; t /= OW;
                const int oh = t % OH; t /= OH;
                const int b = t;

                if (oc < C) {
                    float sy = (oh + 0.5f) * 0.5f - 0.5f;
                    if (sy < 0.0f) sy = 0.0f;
                    int y0 = (int)sy;
                    const float fy = sy - (float)y0;
                    const int y1 = (y0 + 1 < H) ? (y0 + 1) : (H - 1);

                    float sx = (ow + 0.5f) * 0.5f - 0.5f;
                    if (sx < 0.0f) sx = 0.0f;
                    int x0 = (int)sx;
                    const float fx = sx - (float)x0;
                    const int x1 = (x0 + 1 < W) ? (x0 + 1) : (W - 1);

                    const float* xb = x + b * H * W * C;
                    const float v00 = xb[((y0 * W + x0) * C) + oc];
                    const float v01 = xb[((y0 * W + x1) * C) + oc];
                    const float v10 = xb[((y1 * W + x0) * C) + oc];
                    const float v11 = xb[((y1 * W + x1) * C) + oc];
                    const float top = (1.0f - fx) * v00 + fx * v01;
                    const float bot = (1.0f - fx) * v10 + fx * v11;
                    y[idx] = (1.0f - fy) * top + fy * bot;
                } else {
                    y[idx] = 0.0f;
                }
            }
        } else {
            const int total_x = B * H * W * C;
            for (int idx = tid; idx < total_x; idx += gstride) {
                int t = idx;
                const int ic = t % C; t /= C;
                const int iw = t % W; t /= W;
                const int ih = t % H; t /= H;
                const int b = t;

                float acc = 0.0f;
                if (ic < K) {
                    for (int iy = 0; iy < 4; ++iy) {
                        const int oh = 2 * ih - 1 + iy;
                        if (oh < 0 || oh >= OH) continue;

                        float sy = (oh + 0.5f) * 0.5f - 0.5f;
                        if (sy < 0.0f) sy = 0.0f;
                        const int y0 = (int)sy;
                        const float fy = sy - (float)y0;
                        const int y1 = (y0 + 1 < H) ? (y0 + 1) : (H - 1);

                        float wy = 0.0f;
                        if (y0 == ih) wy += 1.0f - fy;
                        if (y1 == ih) wy += fy;
                        if (wy == 0.0f) continue;

                        for (int ix = 0; ix < 4; ++ix) {
                            const int ow = 2 * iw - 1 + ix;
                            if (ow < 0 || ow >= OW) continue;

                            float sx = (ow + 0.5f) * 0.5f - 0.5f;
                            if (sx < 0.0f) sx = 0.0f;
                            const int x0 = (int)sx;
                            const float fx = sx - (float)x0;
                            const int x1 = (x0 + 1 < W) ? (x0 + 1) : (W - 1);

                            float wx = 0.0f;
                            if (x0 == iw) wx += 1.0f - fx;
                            if (x1 == iw) wx += fx;
                            if (wx == 0.0f) continue;

                            acc += dy[((b * OH + oh) * OW + ow) * K + ic] * wy * wx;
                        }
                    }
                }
                store(dx+idx,acc,put);
            }
        }
    } else if (op == 4) {
        // PixelShuffle(2): input channels ordered [oc, rh, rw].
        const int OH = 2 * H;
        const int OW = 2 * W;

        if (!Back) {
            const int total = B * OH * OW * K;
            for (int idx = tid; idx < total; idx += gstride) {
                int t = idx;
                const int oc = t % K; t /= K;
                const int ow = t % OW; t /= OW;
                const int oh = t % OH; t /= OH;
                const int b = t;

                const int rh = oh & 1;
                const int rw = ow & 1;
                const int ih = oh >> 1;
                const int iw = ow >> 1;
                const int ic = oc * 4 + rh * 2 + rw;
                if (ic < C)
                    y[idx] = x[((b * H + ih) * W + iw) * C + ic];
                else
                    y[idx] = 0.0f;
            }
        } else {
            const int total_x = B * H * W * C;
            for (int idx = tid; idx < total_x; idx += gstride) {
                int t = idx;
                const int ic = t % C; t /= C;
                const int iw = t % W; t /= W;
                const int ih = t % H; t /= H;
                const int b = t;

                const int oc = ic >> 2;
                if (oc < K) {
                    const int rem = ic & 3;
                    const int rh = rem >> 1;
                    const int rw = rem & 1;
                    const int oh = (ih << 1) + rh;
                    const int ow = (iw << 1) + rw;
                    store(dx+idx,dy[((b * OH + oh) * OW + ow) * K + oc],put);
                }
            }
        }
    }
}
