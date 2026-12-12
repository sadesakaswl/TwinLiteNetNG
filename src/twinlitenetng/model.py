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
    def __init__(self, num_node: int, num_channel: int, *, linear: bool = False) -> None:
        super(GCN, self).__init__()
        self.linear = linear
        self.conv1 = (
            nn.Linear(num_node, num_node, bias=False) if linear
            else nn.Conv2d(num_node, num_node, kernel_size=1, bias=False)
        )
        self.act = nn.SiLU()
        self.conv2 = nn.Linear(num_channel, num_channel, bias=False)
    def forward(self, x: Tensor) -> Tensor:
        # x: [B, bin_num_h * bin_num_w, K, C]; conv1 mixes the bin axis.
        out = self.conv1(x.movedim(1, -1)).movedim(-1, 1) if self.linear else self.conv1(x)
        out = self.act(out + x)
        out = self.conv2(out)
        return out
class CAAM(nn.Module):
    """
    Class Activation Attention Module
    """
    def __init__(
        self, feat_in: int, num_classes: int, bin_size: tuple[int, int], norm_layer: type[nn.Module],
        *, linear: bool = False,
    ) -> None:
        super(CAAM, self).__init__()
        feat_inner = feat_in // 2
        self.linear = linear
        self.norm_layer = norm_layer
        self.bin_size = bin_size
        self.dropout = nn.Dropout2d(0.1)
        self.conv_cam = (
            nn.Linear(feat_in, num_classes) if linear
            else nn.Conv2d(feat_in, num_classes, kernel_size=1)
        )
        self.pool_cam = nn.AdaptiveAvgPool2d(bin_size)
        self.sigmoid = nn.Sigmoid()

        bin_num = bin_size[0] * bin_size[1]
        self.gcn = GCN(bin_num, feat_in, linear=linear)
        self.fuse = nn.Linear(bin_num, 1) if linear else nn.Conv2d(bin_num, 1, kernel_size=1)
        self.proj_query = nn.Linear(feat_in, feat_inner)
        self.proj_key = nn.Linear(feat_in, feat_inner)
        self.proj_value = nn.Linear(feat_in, feat_inner)

        self.conv_out = nn.Sequential(
            nn.Linear(feat_inner, feat_in, bias=False) if linear
            else nn.Conv2d(feat_inner, feat_in, kernel_size=1, bias=False),
            norm_layer(feat_in),
            nn.SiLU()
        )
        self.act = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        cam = (
            self.conv_cam(x.movedim(1, -1)).movedim(-1, 1) if self.linear else self.conv_cam(x)
        ) # [B, K, H, W]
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
        global_feats = (
            self.fuse(local_feats.movedim(1, -1)).movedim(-1, 1) if self.linear else self.fuse(local_feats)
        ) # [B, 1, K, C]
        global_feats = self.act(global_feats)

        query = self.proj_query(x) # [B, bin_num_h * bin_num_w, rH * rW, C//2]
        key = self.proj_key(local_feats) # [B, bin_num_h * bin_num_w, K, C//2]
        # Share values across bins while keeping the last stride at 1 for SDPA.
        value = self.proj_value(global_feats).expand(-1, x.shape[1], -1, -1) # [B, bin_num_h * bin_num_w, K, C//2]

        out = F.scaled_dot_product_attention(query, key, value, scale=1.0, dropout_p=0.0)
        out = out.reshape(B, -1, rH, rW, value.shape[-1]) # [B, bin_num_h * bin_num_w, rH, rW, C//2]
        if self.linear:
            out = self.conv_out[0](out)
            out = patch_recover(out, self.bin_size) # [B, C, H, W]
            out_conv = self.conv_out[2](self.conv_out[1](out))
        else:
            out = patch_recover(out, self.bin_size) # [B, C//2, H, W]
            out_conv = self.conv_out(out)
        out = residual + out_conv

        return out


class LinearCAAMProjection(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Linear(in_channels, out_channels, bias=False),
            nn.LayerNorm(out_channels),
            nn.SiLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class ConvBatchnormRelu(nn.Module):
    '''
    This class defines the convolution layer with batch normalization and SiLU activation
    '''

    def __init__(self, nIn: int, nOut: int, kSize: int = 3, stride: int = 1, groups: int = 1, dropout_rate: float = 0.0) -> None:
        '''

        :param nIn: number of input channels
        :param nOut: number of output channels
        :param kSize: kernel size
        :param stride: stride rate for down-sampling. Default is 1
        '''
        super().__init__()
        padding = int((kSize - 1) / 2)
        self.conv = nn.Conv2d(nIn, nOut, kSize, stride=stride, padding=padding, bias=False, groups=groups)
        self.bn = nn.BatchNorm2d(nOut)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else None

    def forward(self, input: Tensor) -> Tensor:
        '''
        :param input: input feature map
        :return: transformed feature map
        '''
        output = self.conv(input)
        # output = self.conv1(output)
        output = self.bn(output)
        output = self.act(output)
        if self.dropout:
            output = self.dropout(output)
        return output


class DilatedConv(nn.Module):
    '''
    This class defines the dilated convolution.
    '''

    def __init__(self, nIn: int, nOut: int, kSize: int, stride: int = 1, d: int = 1, groups: int = 1) -> None:
        '''
        :param nIn: number of input channels
        :param nOut: number of output channels
        :param kSize: kernel size
        :param stride: optional stride rate for down-sampling
        :param d: optional dilation rate
        '''
        super().__init__()
        padding = int((kSize - 1) / 2) * d
        self.conv = nn.Conv2d(nIn, nOut,kSize, stride=stride, padding=padding, bias=False,
                              dilation=d, groups=groups)

    def forward(self, input: Tensor) -> Tensor:
        '''
        :param input: input feature map
        :return: transformed feature map
        '''
        output = self.conv(input)
        return output

class BatchnormRelu(nn.Module):
    '''
        This class groups batch normalization and SiLU activation
    '''
    def __init__(self, nOut: int) -> None:
        '''
        :param nOut: output feature maps
        '''
        super().__init__()
        self.nOut=nOut
        self.bn = nn.BatchNorm2d(nOut, eps=1e-03)
        self.act = nn.SiLU()

    def forward(self, input: Tensor) -> Tensor:
        '''
        :param input: input feature map
        :return: normalized and thresholded feature map
        '''
        output = self.bn(input)
        output = self.act(output)
        return output


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, nin: int, nout: int, kernel_size: int = 3, stride: int = 1, dilation: int = 1) -> None:
        super(DepthwiseSeparableConv, self).__init__()
        padding = int((kernel_size - 1) / 2) * dilation
        self.depthwise = nn.Conv2d(nin, nin, kernel_size, stride, padding, dilation, groups=nin, bias=False)
        self.pointwise = nn.Conv2d(nin, nout, 1, 1, 0, 1, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x

class StrideESP(nn.Module):
    def __init__(self, nIn: int, nOut: int) -> None:
        super().__init__()
        n = int(nOut/5)
        n1 = nOut - 4*n
        self.c1 = DilatedConv(nIn, n, 3, 2)
        self.d1 = DilatedConv(n, n1, 3, 1, 1)
        self.d2 = DilatedConv(n, n, 3, 1, 2)
        self.d4 = DilatedConv(n, n, 3, 1, 4)
        self.d8 = DilatedConv(n, n, 3, 1, 8)
        self.d16 = DilatedConv(n, n, 3, 1, 16)
        self.bn = nn.BatchNorm2d(nOut, eps=1e-3)
        self.act = nn.SiLU()

    def forward(self, input: Tensor) -> Tensor:
        output1 = self.c1(input)
        d1 = self.d1(output1)
        d2 = self.d2(output1)
        d4 = self.d4(output1)
        d8 = self.d8(output1)
        d16 = self.d16(output1)

        add1 = d2
        add2 = add1 + d4
        add3 = add2 + d8
        add4 = add3 + d16

        combine = torch.cat([d1, add1, add2, add3, add4],1)
        output = self.bn(combine)
        output = self.act(output)
        return output


class DepthwiseESP(nn.Module):
    '''
    This class defines the ESP block, which is based on the following principle
        Reduce ---> Split ---> Transform --> Merge
    '''
    def __init__(self, nIn: int, nOut: int, add: bool = True) -> None:
        '''
        :param nIn: number of input channels
        :param nOut: number of output channels
        :param add: if true, add a residual connection through identity operation. You can use projection too as
                in ResNet paper, but we avoid to use it if the dimensions are not the same because we do not want to
                increase the module complexity
        '''
        super().__init__()
        n = max(int(nOut/5),1)
        n1 = max(nOut - 4*n,1)
        self.c1 = DepthwiseSeparableConv(nIn, n, 1, 1)
        self.d1 = DepthwiseSeparableConv(n, n1, 3, 1, 1) # dilation rate of 2^0
        self.d2 = DepthwiseSeparableConv(n, n, 3, 1, 2) # dilation rate of 2^1
        self.d4 = DepthwiseSeparableConv(n, n, 3, 1, 4) # dilation rate of 2^2
        self.d8 = DepthwiseSeparableConv(n, n, 3, 1, 8) # dilation rate of 2^3
        self.d16 = DepthwiseSeparableConv(n, n, 3, 1, 16) # dilation rate of 2^4
        self.bn = BatchnormRelu(nOut)
        self.add = add

    def forward(self, input: Tensor) -> Tensor:
        '''
        :param input: input feature map
        :return: transformed feature map
        '''
        # reduce
        output1 = self.c1(input)
        # split and transform
        d1 = self.d1(output1)
        d2 = self.d2(output1)
        d4 = self.d4(output1)
        d8 = self.d8(output1)
        d16 = self.d16(output1)
        # heirarchical fusion for de-gridding
        add1 = d2
        add2 = add1 + d4
        add3 = add2 + d8
        add4 = add3 + d16
        #merge
        combine = torch.cat([d1, add1, add2, add3, add4], 1)
        if self.add:
            combine = input + combine
        output = self.bn(combine)
        return output

class AvgDownsampler(nn.Module):
    '''
    This class projects the input image to the same spatial dimensions as the feature map.
    For example, if the input image is 512 x512 x3 and spatial dimensions of feature map size are 56x56xF, then
    this class will generate an output of 56x56x3
    '''
    def __init__(self, samplingTimes: int) -> None:
        '''
        :param samplingTimes: The rate at which you want to down-sample the image
        '''
        super().__init__()
        self.pool = nn.ModuleList()
        for i in range(0, samplingTimes):
            #pyramid-based approach for down-sampling
            self.pool.append(nn.AvgPool2d(3, stride=2, padding=1))

    def forward(self, input: Tensor) -> Tensor:
        '''
        :param input: Input RGB Image
        :return: down-sampled image (pyramid-based approach)
        '''
        for pool in self.pool:
            input = pool(input)
        return input


class PixelRMSNorm(nn.RMSNorm):
    """Normalize channels per pixel, retaining a learned offset like the old BN."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__(channels, eps=eps)
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: Tensor) -> Tensor:
        return (super().forward(x.movedim(1, -1)) + self.bias).movedim(-1, 1)


class SpatialLinear(nn.Module):
    """Filter spatially (and optionally downsample) before mixing channels per pixel."""

    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1,
                 norm_layer: type[nn.Module] = PixelRMSNorm) -> None:
        super().__init__()
        # Use a wider spatial window when replacing the multi-scale ESP downsamplers.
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
        self.norm = norm_layer(out_channels)
        self.act = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        x = self.spatial(x)
        x = self.mix(x.movedim(1, -1)).movedim(-1, 1)
        return self.act(self.norm(x))


class SplitSpatialMixer(nn.Module):
    """Keep one channel split local and filter the other three spatially."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        width = channels // 4
        if width == 0:
            raise ValueError("SplitSpatialMixer requires at least four channels")
        self.split_sizes = (channels - 3 * width, width, width, width)
        self.branches = nn.ModuleList([
            nn.Identity(),
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            nn.Conv2d(width, width, (1, 7), padding=(0, 3), groups=width, bias=False),
            nn.Conv2d(width, width, (7, 1), padding=(3, 0), groups=width, bias=False),
        ])

    def forward(self, x: Tensor) -> Tensor:
        splits = x.split(self.split_sizes, dim=1)
        return torch.cat([branch(split) for branch, split in zip(self.branches, splits)], dim=1)


class SwiGLU(nn.Module):
    """Gate each pixel's channel projection with a separate SiLU projection."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = round(4 * channels / 3)
        self.gate = nn.Linear(channels, hidden, bias=False)
        self.value = nn.Linear(channels, hidden, bias=False)
        self.proj = nn.Linear(hidden, channels, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(F.silu(self.gate(x)) * self.value(x))


class SpatialChannelMixer(nn.Module):
    """Mix nearby pixels with AdamW and channels with three Muon matrices."""

    def __init__(self, channels: int, *, use_eca: bool = False, drop_path: float = 0.0) -> None:
        super().__init__()
        from torchvision.ops import StochasticDepth

        self.spatial = SplitSpatialMixer(channels)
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
    '''
    This class defines the ESPNet-C network in the paper
    '''
    def __init__(self, config: str, *, legacy_batchnorm: bool = False) -> None:
        super().__init__()
        chanel_img = CHANNELS
        model_cfg = MODEL_CONFIGS[config]
        channels = model_cfg["channels"]
        self.level1 = ConvBatchnormRelu(chanel_img, channels[0], stride = 2)
        self.sample1 = AvgDownsampler(1)
        self.sample2 = AvgDownsampler(1)

        linear_mixer = model_cfg.get("linear_mixer", False)
        norm = PixelRMSNorm if linear_mixer and not legacy_batchnorm else nn.BatchNorm2d
        if norm is PixelRMSNorm:
            self.level1.bn = norm(channels[0])

        def fusion(in_channels: int, out_channels: int) -> nn.Module:
            if linear_mixer:
                return SpatialLinear(in_channels, out_channels, norm_layer=norm)
            return ConvBatchnormRelu(in_channels, out_channels)

        def downsample(in_channels: int, out_channels: int) -> nn.Module:
            if linear_mixer:
                return SpatialLinear(in_channels, out_channels, stride=2, norm_layer=norm)
            return StrideESP(in_channels, out_channels)

        self.b1 = fusion(channels[0] + chanel_img, channels[1])
        self.level2_0 = downsample(channels[1], channels[2])

        def make_stage(width: int, depth: int) -> nn.ModuleList:
            if not linear_mixer:
                return nn.ModuleList(DepthwiseESP(width, width) for _ in range(depth))
            return nn.ModuleList(
                SpatialChannelMixer(
                    width,
                    use_eca=i == depth - 1,
                    drop_path=0.1 * i / max(depth - 1, 1),
                )
                for i in range(depth)
            )

        self.level2 = make_stage(channels[2], model_cfg["p"])
        self.b2 = fusion(channels[3] + chanel_img, channels[3] + chanel_img)

        self.level3_0 = downsample(channels[3] + chanel_img, channels[3])
        self.level3 = make_stage(channels[3], model_cfg["q"])
        self.b3 = fusion(channels[4], channels[2])

    def forward(self, input: Tensor, *, learned_skips: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        '''
        :param input: Receives the input RGB image
        :return: 1/8 encoder output, then 1/2 and 1/4 skips (learned or pooled RGB)
        '''
        output0 = self.level1(input)
        inp1 = self.sample1(input)
        inp2 = self.sample2(inp1)  # Reuse the half-resolution RGB pool.
        output0_cat = self.b1(torch.cat([output0, inp1], 1))
        output1_0 = self.level2_0(output0_cat) # down-sampled

        for i, layer in enumerate(self.level2):
            if i==0:
                output1 = layer(output1_0)
            else:
                output1 = layer(output1)

        output1_cat = self.b2(torch.cat([output1,  output1_0, inp2], 1))
        output2_0 = self.level3_0(output1_cat)
        for i, layer in enumerate(self.level3):
            if i==0:
                output2 = layer(output2_0)
            else:
                output2 = layer(output2)
        output2_cat=torch.cat([output2_0, output2], 1)
        out_encoder = self.b3(output2_cat)

        if learned_skips:
            return out_encoder, output0_cat, output1_cat
        return out_encoder,inp1,inp2

class UpSimpleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.deconv = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2, padding=0, output_padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-03)
        self.act = nn.SiLU()

    def forward(self, input: Tensor) -> Tensor:
        output = self.deconv(input)
        output = self.bn(output)
        output = self.act(output)
        return output

class UpConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, sub_dim: int = 3, last: bool = False, kernel_size: int = 3) -> None:
        super(UpConvBlock, self).__init__()
        self.last=last
        self.up_conv = UpSimpleBlock(in_channels, out_channels)
        if not last:
            self.conv1 = ConvBatchnormRelu(out_channels+sub_dim,out_channels,kernel_size)
        self.conv2 = ConvBatchnormRelu(out_channels,out_channels,kernel_size)

    def forward(self, x: Tensor, ori_img: Tensor | None = None) -> Tensor:
        x = self.up_conv(x)
        if not self.last:
            assert ori_img is not None
            x = torch.cat([x, ori_img], dim=1)
            x = self.conv1(x)
        x = self.conv2(x)
        return x

class MuonSkipProjection(nn.Module):
    """Compress learned encoder taps per pixel, once even for the twin heads."""

    def __init__(self, channels: tuple[int, int, int, int, int]) -> None:
        super().__init__()
        self.fine = nn.Linear(channels[1], min(channels[0], 8), bias=False)
        self.coarse = nn.Linear(channels[3] + CHANNELS, channels[0], bias=False)

    def forward(self, fine: Tensor, coarse: Tensor) -> tuple[Tensor, Tensor]:
        fine = self.fine(fine.movedim(1, -1)).movedim(-1, 1)
        coarse = self.coarse(coarse.movedim(1, -1)).movedim(-1, 1)
        return fine, coarse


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
        self.residual_folded = False
        groups = next(g for g in range(min(8, out_channels), 0, -1) if out_channels % g == 0)
        self.norm = nn.GroupNorm(groups, out_channels, eps=1e-03)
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
        spatial = self.spatial(x)
        if not self.residual_folded:
            spatial = x + spatial
        x = F.silu(self.norm(spatial))
        if self.linear_fusion:
            skip = skip.movedim(1, -1)
            gate = torch.sigmoid(self.gate(torch.cat((x.movedim(1, -1), skip), dim=-1)))
            return x + (gate * self.skip_proj(skip)).movedim(-1, 1)
        gate = torch.sigmoid(x * self.gate_scale[None, :, None, None] + self.gate_bias[None, :, None, None])
        return x + gate.to(x.dtype) * skip


class MuonDecoder(nn.Module):
    def __init__(self, channels: tuple[int, int, int, int, int], *, directional: bool = False,
                 legacy_batchnorm: bool = False) -> None:
        super().__init__()
        fine_width = min(channels[0], 8)
        self.coarse = MuonUpBlock(channels[1], channels[0], (3, 3), linear_fusion=True)
        # Give the lane head a vertical bias without adding another spatial pass.
        self.fine = MuonUpBlock(channels[0], fine_width, (5, 1) if directional else (3, 3))
        if legacy_batchnorm:
            for block in (self.coarse, self.fine):
                block.norm = nn.BatchNorm2d(block.spatial.out_channels, eps=1e-3)
        self.classifier = nn.Linear(fine_width, 2)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Old checkpoints stored this per-pixel projection as a 1x1 Conv2d.
        key = prefix + "classifier.weight"
        weight = state_dict.get(key)
        if weight is not None and weight.shape == (*self.classifier.weight.shape, 1, 1):
            state_dict[key] = weight.flatten(1)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, x: Tensor, fine: Tensor, coarse: Tensor, size: tuple[int, int]) -> Tensor:
        x = self.fine(self.coarse(x, coarse), fine)
        logits = self.classifier(x.movedim(1, -1)).movedim(-1, 1)
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


class SingleLiteNetPlus(nn.Module):
    '''
    This class defines the ESPNet network
    '''

    def __init__(self, config: str = "nano", *, directional: bool = False, legacy_batchnorm: bool = False) -> None:
        super().__init__()
        channels = MODEL_CONFIGS[config]["channels"]
        self.encoder = Encoder(config, legacy_batchnorm=legacy_batchnorm)
        linear = MODEL_CONFIGS[config].get("linear_mixer", False)
        self.caam = CAAM(
            channels[2], channels[2], (2, 4), PixelRMSNorm if linear and not legacy_batchnorm else nn.BatchNorm2d, linear=linear,
        )
        self.conv_caam = (
            LinearCAAMProjection(channels[2], channels[1]) if self.caam.linear
            else ConvBatchnormRelu(channels[2], channels[1])
        )

        self.use_muon_decoder = MODEL_CONFIGS[config].get("linear_mixer", False)
        if self.use_muon_decoder:
            self.skip_projection = MuonSkipProjection(channels)
            self.decoder = MuonDecoder(channels, directional=directional, legacy_batchnorm=legacy_batchnorm)
        else:
            self.up_1 = UpConvBlock(channels[1],channels[0]) # out: Hx4, Wx4
            self.up_2 = UpConvBlock(channels[0],8) #out: Hx2, Wx2
            self.out = UpConvBlock(8,2,last=True)


    def forward(self, input: Tensor) -> Tensor:
        '''
        :param input: RGB image
        :return: transformed feature map
        '''
        out_encoder,inp1,inp2=self.encoder(input, learned_skips=self.use_muon_decoder)

        out_caam=self.caam(out_encoder)
        out_caam=self.conv_caam(out_caam)

        if self.use_muon_decoder:
            fine, coarse = self.skip_projection(inp1, inp2)
            return self.decoder(out_caam, fine, coarse, (input.size(-2), input.size(-1)))

        out=self.up_1(out_caam,inp2)
        out=self.up_2(out,inp1)
        out=self.out(out)


        return out

class TwinLiteNetPlus(nn.Module):
    '''
    This class defines the ESPNet network
    '''

    def __init__(self, config: str = "nano", *, legacy_batchnorm: bool = False) -> None:
        super().__init__()
        channels = MODEL_CONFIGS[config]["channels"]
        self.encoder = Encoder(config, legacy_batchnorm=legacy_batchnorm)
        self.sigle_ll = False
        self.sigle_da = False
        linear = MODEL_CONFIGS[config].get("linear_mixer", False)
        self.caam = CAAM(
            channels[2], channels[2], (2, 4), PixelRMSNorm if linear and not legacy_batchnorm else nn.BatchNorm2d, linear=linear,
        )
        self.conv_caam = (
            LinearCAAMProjection(channels[2], channels[1]) if self.caam.linear
            else ConvBatchnormRelu(channels[2], channels[1])
        )

        self.use_muon_decoder = MODEL_CONFIGS[config].get("linear_mixer", False)
        if self.use_muon_decoder:
            self.skip_projection = MuonSkipProjection(channels)
            self.decoder_da = MuonDecoder(channels, legacy_batchnorm=legacy_batchnorm)
            self.decoder_ll = MuonDecoder(channels, directional=True, legacy_batchnorm=legacy_batchnorm)
        else:
            self.up_1_da = UpConvBlock(channels[1],channels[0]) # out: Hx4, Wx4
            self.up_2_da = UpConvBlock(channels[0],8) #out: Hx2, Wx2
            self.out_da = UpConvBlock(8,2,last=True)

            self.up_1_ll = UpConvBlock(channels[1],channels[0]) # out: Hx4, Wx4
            self.up_2_ll = UpConvBlock(channels[0],8) #out: Hx2, Wx2
            self.out_ll = UpConvBlock(8,2,last=True)


    def forward(self, input: Tensor) -> tuple[Tensor, Tensor]:
        '''
        :param input: RGB image
        :return: transformed feature map
        '''
        out_encoder,inp1,inp2=self.encoder(input, learned_skips=self.use_muon_decoder)

        out_caam=self.caam(out_encoder)
        out_caam=self.conv_caam(out_caam)

        if self.use_muon_decoder:
            fine, coarse = self.skip_projection(inp1, inp2)
            size = (input.size(-2), input.size(-1))
            return self.decoder_da(out_caam, fine, coarse, size), self.decoder_ll(out_caam, fine, coarse, size)

        out_da=self.up_1_da(out_caam,inp2)
        out_da=self.up_2_da(out_da,inp1)
        out_da=self.out_da(out_da)

        out_ll=self.up_1_ll(out_caam,inp2)
        out_ll=self.up_2_ll(out_ll,inp1)
        out_ll=self.out_ll(out_ll)


        return out_da,out_ll
