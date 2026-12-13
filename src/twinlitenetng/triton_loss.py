"""FP32 CUDA focal and Tversky loss for compact binary masks (first-order autograd).

Each tile reduces both classes to ten partials. The final reduction saves only
four scalars per class and the mean Tversky error for backward, which recomputes
pixel probabilities from logits rather than retaining full-resolution maps.
"""

import torch
import triton as tr
import triton.language as tl
from torch.library import wrap_triton
from triton.language.extra.cuda import libdevice as lib

from .data import LABEL_SIZE, PAD_ROWS
from .losses import SegmentationLoss

_H, _W = LABEL_SIZE[0] + 2 * PAD_ROWS, LABEL_SIZE[1]
_BLOCK = 1024


@tr.jit
def _pixels(X, T, B: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
            P: tl.constexpr, XS: tl.constexpr, TS: tl.constexpr, K: tl.constexpr):
    i = tl.program_id(0) * K + tl.arange(0, K)
    n, h, w = i // (H * W), i // W % H, i % W
    valid = (n < B) & (h >= P) & (h < H - P)
    xoff = n * XS[0] + h * XS[2] + w * XS[3]
    y1 = tl.load(T + n * TS[0] + (h - P) * TS[1] + w * TS[2], valid, 0).to(tl.float32)
    x0 = tl.load(X + xoff, valid, 0)
    x1 = tl.load(X + xoff + XS[1], valid, 0)
    m = tl.maximum(x0, x1, propagate_nan=tl.PropagateNan.ALL)
    e0, e1 = lib.exp(x0 - m), lib.exp(x1 - m)
    inv = tl.div_rn(1.0, e0 + e1)
    return i, valid, x0, x1, 1.0 - y1, y1, e0 * inv, e1 * inv


@tr.jit
def _pow(x, G: tl.constexpr):
    if G == 0.0:
        return tl.full((), 1.0, tl.float32)
    elif G == 1.0:
        return x
    elif G == 2.0:
        return x * x
    else:
        return lib.pow(x, G)


@tr.jit
def _focal(x, y, A: tl.constexpr):
    # Match the FP32 BCEWithLogits expression, including its rounding before exp.
    log_sigmoid = tl.minimum(x, 0.0) - lib.log1p(lib.exp(-tl.abs(x)))
    b = (1.0 - y) * x - log_sigmoid
    e = lib.exp(-b)
    w = A * y + (1.0 - A) * (1.0 - y)
    return b, e, 1.0 - e, w


@tr.jit
def _partials(PART, x, y, p, valid, L: tl.constexpr, A: tl.constexpr, G: tl.constexpr):
    b, _, q, w = _focal(x, y, A)
    tl.store(PART + 0 * L, tl.sum(tl.where(valid, _pow(q, G) * b * w, 0.0), 0))
    tl.store(PART + 1 * L, tl.sum(tl.where(valid, p * y, 0.0), 0))
    tl.store(PART + 2 * L, tl.sum(tl.where(valid, p * (1.0 - y), 0.0), 0))
    tl.store(PART + 3 * L, tl.sum(tl.where(valid, (1.0 - p) * y, 0.0), 0))
    tl.store(PART + 4 * L, tl.max((valid & (y != 0.0)).to(tl.float32), 0))


@tr.jit
def _forward_tiles(X, T, PART, B: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                   P: tl.constexpr, XS: tl.constexpr, TS: tl.constexpr,
                   L: tl.constexpr, A: tl.constexpr, G: tl.constexpr, K: tl.constexpr):
    _, ok, x0, x1, y0, y1, p0, p1 = _pixels(X, T, B, H, W, P, XS, TS, K)
    out = PART + tl.program_id(0)
    _partials(out, x0, y0, p0, ok, L, A, G)
    _partials(out + 5 * L, x1, y1, p1, ok, L, A, G)


@tr.jit
def _total(PART, L: tl.constexpr, K: tl.constexpr):
    lane = tl.arange(0, K)
    acc = tl.full((K,), 0.0, tl.float32)
    for start in range(tr.cdiv(L, K)):
        i = start * K + lane
        acc += tl.load(PART + i, i < L, 0.0)
    return tl.sum(acc, 0)


@tr.jit
def _finish_class(PART, STATE, N: tl.constexpr, L: tl.constexpr,
                  A: tl.constexpr, K: tl.constexpr):
    o = _total(PART + L, L, K)
    fp = _total(PART + 2 * L, L, K)
    fn = _total(PART + 3 * L, L, K)
    present = (_total(PART + 4 * L, L, K) > 0.0).to(tl.float32)
    d = o + A * fp + (1.0 - A) * fn
    c = tl.maximum(d, 1e-7, propagate_nan=tl.PropagateNan.ALL)
    s = tl.div_rn(o, c)
    tl.store(STATE + 0, c)
    tl.store(STATE + 1, s)
    tl.store(STATE + 2, (d >= 1e-7).to(tl.float32))
    tl.store(STATE + 3, present)
    return tl.div_rn(_total(PART, L, K), N), (1.0 - s) * present


@tr.jit
def _finish(PART, F, V, STATE, N: tl.constexpr, L: tl.constexpr,
            A: tl.constexpr, G: tl.constexpr, K: tl.constexpr):
    f0, v0 = _finish_class(PART, STATE, N, L, A, K)
    f1, v1 = _finish_class(PART + 5 * L, STATE + 4, N, L, A, K)
    mean = (v0 + v1) * 0.5
    tl.store(STATE + 8, mean)
    tl.store(F, f0 + f1)
    tl.store(V, _pow(mean, G))


@tr.jit
def _focal_grad(x, y, g, A: tl.constexpr, G: tl.constexpr):
    b, e, q, w = _focal(x, y, A)
    g = g * w
    db = g * _pow(q, G)
    if G != 0.0:
        db += ((g * b) * (G * _pow(q, G - 1.0))) * e
    sigmoid = tl.div_rn(1.0, 1.0 + lib.exp(-x))
    return (sigmoid - y) * db


@tr.jit
def _prob_grad(STATE, y, g, A: tl.constexpr):
    d = tl.load(STATE + 0)
    score = tl.load(STATE + 1)
    unclamped = tl.load(STATE + 2) != 0.0
    ds = -(g * tl.load(STATE + 3))
    dd = tl.where(unclamped, -ds * tl.div_rn(score, d), 0.0)
    do = tl.div_rn(ds, d) + dd
    return (do * y + (dd * A) * (1.0 - y)) - (dd * (1.0 - A)) * y


@tr.jit
def _backward(X, T, STATE, DF, DV, DX, B: tl.constexpr, H: tl.constexpr,
              W: tl.constexpr, P: tl.constexpr, XS: tl.constexpr, TS: tl.constexpr,
              DS: tl.constexpr, AF: tl.constexpr, GF: tl.constexpr,
              AV: tl.constexpr, GV: tl.constexpr, K: tl.constexpr):
    i, ok, x0, x1, y0, y1, p0, p1 = _pixels(X, T, B, H, W, P, XS, TS, K)
    gf = tl.div_rn(tl.load(DF), B * (H - 2 * P) * W)
    if GV == 0.0:
        gv = 0.0
    else:
        gv = (tl.load(DV) * (GV * _pow(tl.load(STATE + 8), GV - 1.0))) * 0.5
    g0 = _prob_grad(STATE, y0, gv, AV)
    g1 = _prob_grad(STATE + 4, y1, gv, AV)
    dot = p0 * g0 + p1 * g1
    dx0 = _focal_grad(x0, y0, gf, AF, GF) + p0 * (g0 - dot)
    dx1 = _focal_grad(x1, y1, gf, AF, GF) + p1 * (g1 - dot)
    off = (i // (H * W)) * DS[0] + (i // W % H) * DS[2] + (i % W) * DS[3]
    tl.store(DX + off, tl.where(ok, dx0, 0.0), i < B * H * W)
    tl.store(DX + off + DS[1], tl.where(ok, dx1, 0.0), i < B * H * W)


class _FusedHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, target, af, gf, av, gv):
        b = x.shape[0]
        tiles = tr.cdiv(b * _H * _W, _BLOCK)
        partial = x.new_empty((10, tiles))
        focal, tversky, state = x.new_empty(()), x.new_empty(()), x.new_empty((9,))
        wrap_triton(_forward_tiles)[(tiles,)](
            x, target, partial, b, _H, _W, PAD_ROWS, x.stride(), target.stride(),
            tiles, af, gf, _BLOCK, enable_fp_fusion=False,
        )
        wrap_triton(_finish)[(1,)](
            partial, focal, tversky, state, b * (_H - 2 * PAD_ROWS) * _W,
            tiles, av, gv, min(2048, tr.next_power_of_2(tiles)), enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, target, state)
        ctx.params = af, gf, av, gv
        return focal, tversky

    @staticmethod
    def backward(ctx, df, dv):
        x, target, state = ctx.saved_tensors
        dx = torch.empty_like(x)
        b = x.shape[0]
        wrap_triton(_backward)[(tr.cdiv(b * _H * _W, _BLOCK),)](
            x, target, state, df, dv, dx, b, _H, _W, PAD_ROWS, x.stride(),
            target.stride(), dx.stride(), *ctx.params, _BLOCK, enable_fp_fusion=False,
        )
        return dx, None, None, None, None, None


def _supported(x, target):
    return (
        x.is_cuda and x.layout == torch.strided and x.dtype == torch.float32
        and x.ndim == 4 and x.shape[0] > 0 and x.shape[1:] == (2, _H, _W)
        and (x.is_contiguous() or x.is_contiguous(memory_format=torch.channels_last))
        and (torch.compiler.is_compiling() or not x.is_neg())
        and target.device == x.device and target.layout == torch.strided
        and target.dtype == torch.bool and target.shape == (x.shape[0], _H - 2 * PAD_ROWS, _W)
        and target.is_contiguous()
    )


class FusedSegmentationLoss(SegmentationLoss):
    def forward(self, logits: tuple[torch.Tensor, ...], targets: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        if (not logits or len(logits) != len(targets) or len(logits) != len(self.tversky)
                or not all(_supported(x, y) for x, y in zip(logits, targets))):
            return super().forward(logits, targets)
        focal, tversky = [], []
        for x, y, (alpha, gamma) in zip(logits, targets, self.tversky, strict=True):
            f, v = _FusedHead.apply(x, y, self.hyp.alpha3, self.hyp.gamma3, alpha, gamma)
            focal.append(f)
            tversky.append(v)
        return torch.stack(focal).sum(), torch.stack(tversky).sum()
