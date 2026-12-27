import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .settings import CHANNELS, MODEL_CONFIGS


def patch_split(input: Tensor, bin_size: tuple[int, int]) -> Tensor:
    """
    b c (bh rh) (bw rw) -> b (bh bw) rh rw c
    """
    B, C, H, W = input.size()
    bin_num_h = bin_size[0]
    bin_num_w = bin_size[1]
    rH = H // bin_num_h
    rW = W // bin_num_w
    out = input.view(B, C, bin_num_h, rH, bin_num_w, rW)
    out = out.permute(0,2,4,3,5,1).contiguous() # [B, bin_num_h, bin_num_w, rH, rW, C]
    out = out.view(B,-1,rH,rW,C) # [B, bin_num_h * bin_num_w, rH, rW, C]
    return out

def patch_recover(input: Tensor, bin_size: tuple[int, int]) -> Tensor:
    """
    b (bh bw) rh rw c -> b c (bh rh) (bw rw)
    """
    B, N, rH, rW, C = input.size()
    bin_num_h = bin_size[0]
    bin_num_w = bin_size[1]
    H = rH * bin_num_h
    W = rW * bin_num_w
    out = input.view(B, bin_num_h, bin_num_w, rH, rW, C)
    out = out.permute(0,5,1,3,2,4).contiguous() # [B, C, bin_num_h, rH, bin_num_w, rW]
    out = out.view(B, C, H, W) # [B, C, H, W]
    return out

class GCN(nn.Module):
    def __init__(self, num_node: int, num_channel: int) -> None:
        super().__init__()
        self.conv1 = nn.Linear(num_node, num_node, bias=False)
        self.act = nn.SiLU()
        self.conv2 = nn.Linear(num_channel, num_channel, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        # Mix the bin axis first, then the channels.
        out = self.conv1(x.movedim(1, -1)).movedim(-1, 1)
        return self.conv2(self.act(out + x))


class CAAM(nn.Module):
    """Class Activation Attention Module."""

    def __init__(self, feat_in: int, num_classes: int, bin_size: tuple[int, int]) -> None:
        super().__init__()
        feat_inner = feat_in // 2
        self.bin_size = bin_size
        self.conv_cam = nn.Linear(feat_in, num_classes)
        self.pool_cam = nn.AdaptiveAvgPool2d(bin_size)
        self.sigmoid = nn.Sigmoid()
        bin_num = bin_size[0] * bin_size[1]
        self.gcn = GCN(bin_num, feat_in)
        self.fuse = nn.Linear(bin_num, 1)
        self.proj_query = nn.Linear(feat_in, feat_inner)
        self.proj_key = nn.Linear(feat_in, feat_inner)
        self.proj_value = nn.Linear(feat_in, feat_inner)
        self.conv_out = nn.Sequential(nn.Linear(feat_inner, feat_in, bias=False), nn.RMSNorm(feat_in, eps=1e-5), nn.SiLU())
        self.act = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        cam = self.conv_cam(x.movedim(1, -1)).movedim(-1, 1)
        cls_score = self.sigmoid(self.pool_cam(cam)) # [B, K, bin_num_h, bin_num_w]

        residual = x # [B, C, H, W]
        cam = patch_split(cam, self.bin_size) # [B, bin_num_h * bin_num_w, rH, rW, K]
        x = patch_split(x, self.bin_size) # [B, bin_num_h * bin_num_w, rH, rW, C]

        B = cam.shape[0]
        rH = cam.shape[2]
        rW = cam.shape[3]
        K = cam.shape[-1]
        C = x.shape[-1]
        cam = cam.view(B, -1, rH*rW, K) # [B, bin_num_h * bin_num_w, rH * rW, K]
        x = x.view(B, -1, rH*rW, C) # [B, bin_num_h * bin_num_w, rH * rW, C]

        bin_confidence = cls_score.view(B,K,-1).transpose(1,2).unsqueeze(3) # [B, bin_num_h * bin_num_w, K, 1]
        pixel_confidence = F.softmax(cam, dim=2)

        local_feats = torch.matmul(pixel_confidence.transpose(2, 3), x) * bin_confidence # [B, bin_num_h * bin_num_w, K, C]
        local_feats = self.gcn(local_feats) # [B, bin_num_h * bin_num_w, K, C]
        # Fuse along the same bin axis as the GCN's node mixer.
        global_feats = self.fuse(local_feats.movedim(1, -1)).movedim(-1, 1)
        global_feats = self.act(global_feats)

        query = self.proj_query(x) # [B, bin_num_h * bin_num_w, rH * rW, C//2]
        key = self.proj_key(local_feats) # [B, bin_num_h * bin_num_w, K, C//2]
        # Share values across bins while keeping the last stride at 1 for SDPA.
        value = self.proj_value(global_feats).expand(-1, x.shape[1], -1, -1) # [B, bin_num_h * bin_num_w, K, C//2]
        if value.is_cuda and value.requires_grad and value.dtype in (torch.float16, torch.bfloat16):
            # FlashAttention backward returns unexpected strides for a broadcast value under Inductor.
            value = value.contiguous()

        out = F.scaled_dot_product_attention(query, key, value, scale=1.0, dropout_p=0.0)
        out = out.reshape(B, -1, rH, rW, value.shape[-1]) # [B, bin_num_h * bin_num_w, rH, rW, C//2]
        return residual + patch_recover(self.conv_out(out), self.bin_size)


class PixelRMSNorm(nn.RMSNorm):
    """Normalize channels per pixel with a learned offset."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__(channels, eps=eps)
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: Tensor) -> Tensor:
        return (super().forward(x.movedim(1, -1)) + self.bias).movedim(-1, 1)


class GroupRMSNorm(nn.Module):
    """Normalize each sample over spatial positions and channels within each group."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-3) -> None:
        super().__init__()
        if num_groups < 1 or num_channels % num_groups:
            raise ValueError("num_groups must be a positive divisor of num_channels")
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: Tensor) -> Tensor:
        z = x.reshape(x.shape[0], self.num_groups, -1)
        # Avoid overflow when squaring half-precision activations.
        if z.dtype in (torch.float16, torch.bfloat16):
            z = z.float()
        z = z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + self.eps)
        y = z.reshape_as(x) * self.weight[:, None, None] + self.bias[:, None, None]
        return y.to(x.dtype)


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, *, decoder: bool = False) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            GroupRMSNorm(2, out_channels) if decoder else PixelRMSNorm(out_channels),
            nn.SiLU(),
        )


def _separable(in_channels: int, out_channels: int, kernel: int, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels, kernel, padding=(kernel // 2) * dilation,
                  dilation=dilation, groups=in_channels, bias=False),
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
    )


class _ESP(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, downsample: bool) -> None:
        super().__init__()
        width = out_channels // 5
        self.downsample = downsample
        self.reduce = (nn.Conv2d(in_channels, width, 3, stride=2, padding=1, bias=False)
                       if downsample else _separable(in_channels, width, 1))
        self.branches = nn.ModuleList()
        for dilation in (1, 2, 4, 8, 16):
            channels = out_channels - 4 * width if dilation == 1 else width
            self.branches.append(
                nn.Conv2d(width, channels, 3, padding=dilation, dilation=dilation, bias=False)
                if downsample else _separable(width, channels, 3, dilation)
            )
        self.norm = PixelRMSNorm(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        reduced = self.reduce(x)
        d1, d2, d4, d8, d16 = [branch(reduced) for branch in self.branches]
        # Plus keeps the first branch separate; it also carries any remainder channels.
        d4 = d4 + d2
        d8 = d8 + d4
        d16 = d16 + d8
        fused = torch.cat((d1, d2, d4, d8, d16), dim=1)
        if not self.downsample:
            fused = fused + x
        return F.silu(self.norm(fused))


class StrideESP(_ESP):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(in_channels, out_channels, downsample=True)


class DepthwiseESP(_ESP):
    def __init__(self, channels: int) -> None:
        super().__init__(channels, channels, downsample=False)


class Encoder(nn.Module):
    def __init__(self, config: str) -> None:
        super().__init__()
        cfg = MODEL_CONFIGS[config]
        stem, fine, mid, deep, merged = cfg["channels"]
        self.level1 = ConvNormAct(CHANNELS, stem, stride=2)
        self.pool = nn.AvgPool2d(3, stride=2, padding=1)
        self.b1 = ConvNormAct(stem + CHANNELS, fine)
        self.level2_0 = StrideESP(fine, mid)
        self.level2 = nn.Sequential(*(DepthwiseESP(mid) for _ in range(cfg["p"])))
        self.b2 = ConvNormAct(2 * mid + CHANNELS, 2 * mid + CHANNELS)
        self.level3_0 = StrideESP(2 * mid + CHANNELS, deep)
        self.level3 = nn.Sequential(*(DepthwiseESP(deep) for _ in range(cfg["q"])))
        self.b3 = ConvNormAct(merged, mid)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        half = self.pool(x)
        quarter = self.pool(half)
        fine = self.b1(torch.cat((self.level1(x), half), dim=1))
        mid = self.level2_0(fine)
        coarse = self.b2(torch.cat((self.level2(mid), mid, quarter), dim=1))
        deep = self.level3_0(coarse)
        encoded = self.b3(torch.cat((deep, self.level3(deep)), dim=1))
        return encoded, half, quarter


def _upsample(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2, bias=False),
        GroupRMSNorm(2, out_channels),
        nn.SiLU(),
    )


class ConvSwiGLU(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = 2 * channels
        self.norm = nn.RMSNorm(channels, eps=1e-5)
        self.gate = nn.Linear(channels, hidden, bias=False)
        self.value = nn.Linear(channels, hidden, bias=False)
        self.spatial = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False)
        self.proj = nn.Linear(hidden, channels, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        z = self.norm(x.movedim(1, -1))
        gate = self.spatial(self.gate(z).movedim(-1, 1))
        update = self.proj(F.silu(gate.movedim(1, -1)) * self.value(z))
        return x + update.movedim(-1, 1)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = _upsample(in_channels, out_channels)
        self.fuse = nn.Sequential(
            ConvNormAct(out_channels + CHANNELS, out_channels, decoder=True),
            ConvNormAct(out_channels, out_channels, decoder=True),
        )
        self.refine = ConvSwiGLU(out_channels)

    def forward(self, x: Tensor, rgb: Tensor) -> Tensor:
        # Stride-2 pooling rounds up on odd sizes; trim the extra row or column.
        x = self.up(x)[..., :rgb.shape[-2], :rgb.shape[-1]]
        return self.refine(self.fuse(torch.cat((x, rgb), dim=1)))


class Decoder(nn.Module):
    def __init__(self, channels: tuple[int, int, int, int, int]) -> None:
        super().__init__()
        self.coarse = UpBlock(channels[1], channels[0])
        self.fine = UpBlock(channels[0], 8)
        self.up = _upsample(8, 2)
        self.classifier = nn.Conv2d(2, 2, 3, padding=1, bias=False)

    def forward(self, x: Tensor, fine: Tensor, coarse: Tensor, size: tuple[int, int]) -> Tensor:
        x = self.fine(self.coarse(x, coarse), fine)
        return self.classifier(self.up(x)[..., :size[0], :size[1]])


class _LiteNetBase(nn.Module):
    def __init__(self, config: str) -> None:
        super().__init__()
        self.channels = MODEL_CONFIGS[config]["channels"]
        self.encoder = Encoder(config)
        width = self.channels[2]
        self.caam = CAAM(width, width, (2, 4))
        self.conv_caam = ConvNormAct(width, self.channels[1])

    def _features(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        encoded, fine, coarse = self.encoder(x)
        return self.conv_caam(self.caam(encoded)), fine, coarse


class SingleLiteNetPlus(_LiteNetBase):
    def __init__(self, config: str = "nano") -> None:
        super().__init__(config)
        self.decoder = Decoder(self.channels)

    def forward(self, input: Tensor) -> Tensor:
        return self.decoder(*self._features(input), input.shape[-2:])


class TwinLiteNetPlus(_LiteNetBase):
    def __init__(self, config: str = "nano") -> None:
        super().__init__(config)
        self.decoder_da = Decoder(self.channels)
        self.decoder_ll = Decoder(self.channels)

    def forward(self, input: Tensor) -> tuple[Tensor, Tensor]:
        features = self._features(input)
        size = input.shape[-2:]
        return self.decoder_da(*features, size), self.decoder_ll(*features, size)
