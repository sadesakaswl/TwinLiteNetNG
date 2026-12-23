import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .model_config import CHANNELS, MODEL_CONFIGS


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
        self.conv_out = nn.Sequential(nn.Linear(feat_inner, feat_in, bias=False), PixelRMSNorm(feat_in), nn.SiLU())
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

        out = F.scaled_dot_product_attention(query, key, value, scale=1.0, dropout_p=0.0)
        out = out.reshape(B, -1, rH, rW, value.shape[-1]) # [B, bin_num_h * bin_num_w, rH, rW, C//2]
        out = patch_recover(self.conv_out[0](out), self.bin_size)
        return residual + self.conv_out[2](self.conv_out[1](out))


class LinearCAAMProjection(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Linear(in_channels, out_channels, bias=False),
            PixelRMSNorm(out_channels),
            nn.SiLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self[0](x.movedim(1, -1)).movedim(-1, 1)
        return self[2](self[1](x))


class Stem(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(CHANNELS, channels, 3, stride=2, padding=1, bias=False)
        self.bn = PixelRMSNorm(channels)  # Keep the stem's state_dict keys stable.
        self.act = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.conv(x)))


class PixelRMSNorm(nn.RMSNorm):
    """Normalize channels per pixel with a learned offset."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__(channels, eps=eps)
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: Tensor) -> Tensor:
        return (super().forward(x.movedim(1, -1)) + self.bias).movedim(-1, 1)


class SpatialLinear(nn.Module):
    """Filter spatially (and optionally downsample) before mixing channels per pixel."""

    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1) -> None:
        super().__init__()
        if stride == 2:
            self.spatial = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, (7, 1), stride=(2, 1), padding=(3, 0),
                          groups=in_channels, bias=False),
                nn.Conv2d(in_channels, in_channels, (1, 7), stride=(1, 2), padding=(0, 3),
                          groups=in_channels, bias=False),
            )
        else:
            self.spatial = nn.Conv2d(
                in_channels, in_channels, 3, stride=stride, padding=1,
                groups=in_channels, bias=False,
            )
        self.mix = nn.Linear(in_channels, out_channels, bias=False)
        self.norm = PixelRMSNorm(out_channels)
        self.act = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        x = self.spatial(x)
        x = self.mix(x.movedim(1, -1)).movedim(-1, 1)
        return self.act(self.norm(x))


class SplitSpatialMixer(nn.Module):
    """Keep one channel split local and filter the other three spatially.

    Each depthwise 3x3 branch uses its stage's dilation as padding.
    """

    def __init__(self, channels: int, dilations: tuple[int, int, int] = (1, 2, 4)) -> None:
        super().__init__()
        width = channels // 4
        if width == 0:
            raise ValueError("SplitSpatialMixer requires at least four channels")
        self.split_sizes = (channels - 3 * width, width, width, width)
        self.branches = nn.ModuleList([
            nn.Identity(),
            *(
                nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation,
                          groups=width, bias=False)
                for dilation in dilations
            ),
        ])

    def forward(self, x: Tensor) -> Tensor:
        splits = x.split(self.split_sizes, dim=1)
        return torch.cat([branch(split) for branch, split in zip(self.branches, splits)], dim=1)


class SwiGLU(nn.Module):
    """Gate each pixel's channel projection with a separate SiLU projection."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = channels
        self.gate = nn.Linear(channels, hidden, bias=False)
        self.value = nn.Linear(channels, hidden, bias=False)
        self.proj = nn.Linear(hidden, channels, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(F.silu(self.gate(x)) * self.value(x))


class SpatialChannelMixer(nn.Module):
    """Mix nearby pixels with AdamW and channels with three Muon matrices."""

    def __init__(
        self, channels: int, *, dilations: tuple[int, int, int] = (1, 2, 4),
        use_eca: bool = False, drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        from torchvision.ops import StochasticDepth

        self.spatial = SplitSpatialMixer(channels, dilations)
        self.mlp = nn.Sequential(nn.RMSNorm(channels, eps=1e-6), SwiGLU(channels))
        # Damp the residual without making it negligible in a shallow stage.
        self.layer_scale = nn.Parameter(torch.full((channels,), 0.1))

        self.eca = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False) if use_eca else None
        self.drop_path = StochasticDepth(drop_path, mode="row")

    def forward(self, x: Tensor) -> Tensor:
        # Linear acts on channels independently at each pixel, not on flattened images.
        features = self.spatial(x).movedim(1, -1)
        residual = self.mlp(features).movedim(-1, 1)
        if self.eca is not None:
            pooled = residual.mean(dim=(2, 3)).unsqueeze(1)
            gate = self.eca(pooled).sigmoid().squeeze(1)
            residual = residual * gate[:, :, None, None]
        residual = residual * self.layer_scale.to(dtype=residual.dtype)[None, :, None, None]
        return x + self.drop_path(residual)


class Encoder(nn.Module):
    def __init__(self, config: str) -> None:
        super().__init__()
        model_cfg = MODEL_CONFIGS[config]
        channels = model_cfg["channels"]
        self.level1 = Stem(channels[0])
        self.sample1 = nn.AvgPool2d(3, stride=2, padding=1)
        self.sample2 = nn.AvgPool2d(3, stride=2, padding=1)
        self.b1 = SpatialLinear(channels[0] + CHANNELS, channels[1])
        self.level2_0 = SpatialLinear(channels[1], channels[2], stride=2)

        def make_stage(width: int, depth: int, dilations: tuple[int, int, int]) -> nn.ModuleList:
            return nn.ModuleList(
                SpatialChannelMixer(
                    width, dilations=dilations,
                    use_eca=i == depth - 1,
                    drop_path=0.1 * i / max(depth - 1, 1),
                )
                for i in range(depth)
            )

        self.level2 = make_stage(channels[2], model_cfg["p"], (1, 2, 4))
        coarse_width = channels[3] + CHANNELS
        self.b2 = SpatialLinear(coarse_width, coarse_width)
        self.level3_0 = SpatialLinear(coarse_width, channels[3], stride=2)
        self.level3 = make_stage(channels[3], model_cfg["q"], (1, 4, 8))
        self.b3 = SpatialLinear(channels[4], channels[2])

    def forward(self, input: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return 1/8 encoder features and learned 1/2 and 1/4 skips."""
        stem = self.level1(input)
        half = self.sample1(input)
        quarter = self.sample2(half)
        fine = self.b1(torch.cat([stem, half], 1))
        first = x = self.level2_0(fine)
        for layer in self.level2:
            x = layer(x)
        coarse = self.b2(torch.cat([x, first, quarter], 1))
        first = x = self.level3_0(coarse)
        for layer in self.level3:
            x = layer(x)
        return self.b3(torch.cat([first, x], 1)), fine, coarse


class MuonSkipProjection(nn.Module):
    """Compress learned encoder taps per pixel with a shared coarse projection.

    Dual-task models pass ``fine_tasks`` to create one fine projection per task;
    single-task models keep a single ``fine`` projection.
    """

    def __init__(
        self, channels: tuple[int, int, int, int, int], *, fine_tasks: tuple[str, ...] = (),
    ) -> None:
        super().__init__()
        if len(set(fine_tasks)) != len(fine_tasks):
            raise ValueError(f"duplicate fine projection tasks: {fine_tasks}")
        self.fine_tasks = fine_tasks
        if fine_tasks:
            for task in fine_tasks:
                self.add_module(
                    f"fine_{task}", nn.Linear(channels[1], min(channels[0], 8), bias=False),
                )
        else:
            self.fine = nn.Linear(channels[1], min(channels[0], 8), bias=False)
        self.coarse = nn.Linear(channels[3] + CHANNELS, channels[0], bias=False)

    def _fine_projection(self, task: str | None) -> nn.Linear:
        if not self.fine_tasks:
            if task is not None:
                raise ValueError("single-task skip projection does not accept a task")
            return self.fine
        if task is None:
            raise ValueError(f"task is required; expected one of {self.fine_tasks}")
        if task not in self.fine_tasks:
            raise ValueError(f"unknown fine projection task {task!r}; expected one of {self.fine_tasks}")
        return getattr(self, f"fine_{task}")

    def project_fine(self, fine: Tensor, task: str | None = None) -> Tensor:
        return self._fine_projection(task)(fine.movedim(1, -1)).movedim(-1, 1)

    def project_coarse(self, coarse: Tensor) -> Tensor:
        return self.coarse(coarse.movedim(1, -1)).movedim(-1, 1)

    def forward(self, fine: Tensor, coarse: Tensor, task: str | None = None) -> tuple[Tensor, Tensor]:
        return self.project_fine(fine, task), self.project_coarse(coarse)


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


class MuonUpBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, kernel: tuple[int, int], *, linear_fusion: bool = False,
    ) -> None:
        super().__init__()
        self.mix = nn.Linear(in_channels, out_channels, bias=False)
        self.spatial = nn.Conv2d(
            out_channels, out_channels, kernel, padding=(kernel[0] // 2, kernel[1] // 2),
            groups=out_channels, bias=False,
        )
        self.norm = GroupRMSNorm(2 if out_channels % 2 == 0 else 1, out_channels)
        self.linear_fusion = linear_fusion
        if linear_fusion:
            self.gate = nn.Linear(2 * out_channels, out_channels, bias=False)
            self.skip_proj = nn.Linear(out_channels, out_channels, bias=False)
            # Start with the same half-strength skip residual as the cheap gate.
            nn.init.zeros_(self.gate.weight)
            nn.init.eye_(self.skip_proj.weight)
        else:
            self.gate_scale = nn.Parameter(torch.zeros(out_channels))
            self.gate_bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        # Narrow the decoder features before upsampling to the skip resolution.
        x = self.mix(x.movedim(1, -1)).movedim(-1, 1)
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = F.silu(self.norm(x + self.spatial(x)))
        if self.linear_fusion:
            skip = skip.movedim(1, -1)
            gate = torch.sigmoid(self.gate(torch.cat((x.movedim(1, -1), skip), dim=-1)))
            return x + (gate * self.skip_proj(skip)).movedim(-1, 1)
        gate = torch.sigmoid(x * self.gate_scale[None, :, None, None] + self.gate_bias[None, :, None, None])
        return x + gate.to(x.dtype) * skip


class MuonDecoder(nn.Module):
    def __init__(self, channels: tuple[int, int, int, int, int], *, directional: bool = False) -> None:
        super().__init__()
        fine_width = min(channels[0], 8)
        self.directional = directional
        self.coarse = MuonUpBlock(channels[1], channels[0], (3, 3), linear_fusion=True)
        # Give the lane head a vertical bias plus horizontal neighbors in one pass.
        self.fine = MuonUpBlock(channels[0], fine_width, (5, 3) if directional else (3, 3))
        if directional:
            # Predict four subpixel offsets per class for learned 2x upsampling.
            self.classifier = nn.Linear(fine_width, 2 * 4)
            self.pixel_shuffle = nn.PixelShuffle(2)
        else:
            self.classifier = nn.Linear(fine_width, 2)

    def forward(self, x: Tensor, fine: Tensor, coarse: Tensor, size: tuple[int, int]) -> Tensor:
        x = self.fine(self.coarse(x, coarse), fine)
        logits = self.classifier(x.movedim(1, -1)).movedim(-1, 1)
        if not self.directional:
            return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
        # Odd inputs have ceil(H / 2) half-resolution features; crop the extra row/column.
        logits = self.pixel_shuffle(logits)
        return logits[..., :size[0], :size[1]]


class _LiteNetBase(nn.Module):
    def __init__(self, config: str, *, fine_tasks: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.channels = MODEL_CONFIGS[config]["channels"]
        width = self.channels[2]
        self.encoder = Encoder(config)
        self.caam = CAAM(width, width, (2, 4))
        self.conv_caam = LinearCAAMProjection(width, self.channels[1])
        self.skip_projection = MuonSkipProjection(self.channels, fine_tasks=fine_tasks)

    def _encoder_features(self, input: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        encoded, fine, coarse = self.encoder(input)
        features = self.conv_caam(self.caam(encoded))
        return features, fine, coarse

    def _features(self, input: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        features, fine, coarse = self._encoder_features(input)
        fine, coarse = self.skip_projection(fine, coarse)
        return features, fine, coarse


class SingleLiteNetPlus(_LiteNetBase):
    def __init__(self, config: str = "nano", *, directional: bool = False) -> None:
        super().__init__(config)
        self.decoder = MuonDecoder(self.channels, directional=directional)

    def forward(self, input: Tensor) -> Tensor:
        features, fine, coarse = self._features(input)
        return self.decoder(features, fine, coarse, (input.size(-2), input.size(-1)))


class TwinLiteNetPlus(_LiteNetBase):
    def __init__(self, config: str = "nano") -> None:
        super().__init__(config, fine_tasks=("da", "ll"))
        self.decoder_da = MuonDecoder(self.channels)
        self.decoder_ll = MuonDecoder(self.channels, directional=True)

    def forward(self, input: Tensor) -> tuple[Tensor, Tensor]:
        features, fine, coarse = self._encoder_features(input)
        size = (input.size(-2), input.size(-1))
        coarse = self.skip_projection.project_coarse(coarse)
        da_fine = self.skip_projection.project_fine(fine, "da")
        ll_fine = self.skip_projection.project_fine(fine, "ll")
        return (
            self.decoder_da(features, da_fine, coarse, size),
            self.decoder_ll(features, ll_fine, coarse, size),
        )
