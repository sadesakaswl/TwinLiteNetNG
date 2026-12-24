"""Training-only visibility effects on the final, unpadded RGB canvas."""

import math
import random

import torch
import torch.nn.functional as F
from torch import Tensor

from .road_surface import _dilate
from .settings import Hyperparameters


def _average(image: Tensor, size: int) -> Tensor:
    return F.avg_pool2d(image, size, stride=1, padding=size // 2, count_include_pad=False)


def _coordinates(image: Tensor) -> tuple[Tensor, Tensor]:
    height, width = image.shape[-2:]
    x = (torch.arange(width, device=image.device, dtype=torch.float32) + 0.5) / width
    y = (torch.arange(height, device=image.device, dtype=torch.float32) + 0.5) / height
    return x[None, :], y[:, None]


def _shadows(rgb: Tensor, x: Tensor, y: Tensor, strength: float) -> Tensor:
    # Several connected canopy/directional shadows, not a lane-shaped black stripe.
    skew = random.uniform(-0.45, 0.45)
    center = random.uniform(0.60, 0.85)
    width = random.uniform(0.075, 0.20)
    phase = random.uniform(0, math.tau)
    edge = 0.010 * torch.sin(27 * x + phase) + 0.004 * torch.sin(63 * x - phase)
    warped = y - center - skew * (x - 0.5) + edge
    width = width * (0.92 + 0.08 * torch.sin(17 * x - phase))
    feather = random.uniform(0.008, 0.028)
    shadow = (0.5 + (width - warped.abs()) / feather).clamp(0, 1)
    if random.random() < 0.6:
        dapple = torch.sin(47 * x + 23 * y + phase) * torch.sin(39 * y - 19 * x + phase)
        shadow = shadow * (0.82 + 0.18 * dapple)
    # Preserve some ambient light, with less attenuation in the blue channel.
    loss = strength * random.uniform(0.76, 0.96) * shadow
    r, g, b = rgb.unbind()
    return torch.stack((r * (1 - loss), g * (1 - 0.96 * loss), b * (1 - 0.88 * loss)))


def _wet_road(rgb: Tensor, x: Tensor, y: Tensor, drivable: Tensor, strength: float) -> Tensor:
    # A rough reflection of the real scene: mirror above the horizon and stretch in depth.
    horizon = random.uniform(0.42, 0.51)
    depth = (y - horizon).clamp_min(0)
    phase = random.uniform(0, math.tau)
    ripple = torch.sin(y * 51 + x * 17 + phase) + 0.45 * torch.sin(y * 127 - x * 23 - phase)
    reflected_x = x + (0.0015 + 0.010 * depth) * ripple
    reflected_y = (horizon - depth * random.uniform(0.60, 1.15)).clamp(0, 1)
    gx, gy = torch.broadcast_tensors(reflected_x, reflected_y)
    grid = torch.stack((2 * gx - 1, 2 * gy - 1), dim=-1)[None]
    background = F.avg_pool2d(rgb[None], 5, stride=1, padding=2, count_include_pad=False)
    reflection = F.grid_sample(background, grid, padding_mode="border", align_corners=False)[0]
    reflection = F.avg_pool2d(reflection, (13, 3), stride=1, padding=(6, 1), count_include_pad=False)
    reflection = torch.lerp(reflection.mean(dim=0, keepdim=True), reflection, 0.45)

    sheen = (0.52 + 0.25 * torch.sin(x * 25 + y * 7 + phase)
             + 0.16 * torch.sin(x * 14 - y * 17 - phase)).clamp(0.12, 0.95)
    wet = ((y - horizon) / 0.09).clamp(0, 1) * (1 - 0.65 * depth)
    # Broader wet asphalt plus local, soft reflections. Do not copy sharp objects onto the road.
    weight = strength * wet * _average(drivable[None].float(), 7)[0] * drivable
    darkened = rgb * (1 - 0.30 * weight)
    return torch.lerp(darkened, reflection, weight * sheen * 0.85)


def _faded_paint(rgb: Tensor, x: Tensor, y: Tensor, lanes: Tensor, strength: float) -> Tensor:
    # Estimate surrounding asphalt without sampling the annotated paint or its immediate edge.
    background = 1 - _dilate(lanes[None, None].float(), 2)[0]
    support = _average(background, 19)
    pavement = _average(rgb * background, 19) / support.clamp_min(1e-6)

    center = random.uniform(0.52, 0.78)
    half_span = random.uniform(0.17, 0.32)
    segment = (1 - (y - center).abs().sub(half_span - 0.04).div(0.04).clamp(0, 1))
    phase = random.uniform(0, math.tau)
    chips = torch.sin(97 * y + 71 * x + phase) * torch.sin(51 * y - 101 * x)
    wear = (0.90 + 0.10 * chips) * segment
    # Keep some original paint even at full strength; never edit background pixels.
    blend = (strength * wear).clamp_max(0.90) * lanes * (support[0] > 0.18)
    return torch.lerp(rgb, pavement, blend)


def augment_road_visibility(
    image: Tensor, hyp: Hyperparameters, *, drivable: Tensor | None, lanes: Tensor | None,
) -> Tensor:
    shadow = min(hyp.road_shadow_strength, hyp.prob_road_shadow) > 0 and random.random() < hyp.prob_road_shadow
    wet = (drivable is not None and min(hyp.wet_road_strength, hyp.prob_wet_road) > 0
           and random.random() < hyp.prob_wet_road)
    fade = (lanes is not None and min(hyp.faded_lane_strength, hyp.prob_faded_lane) > 0
            and random.random() < hyp.prob_faded_lane)
    if not (shadow or wet or fade):
        return image
    x, y = _coordinates(image)
    rgb = image.float()
    if fade and lanes is not None:
        rgb = _faded_paint(rgb, x, y, lanes, hyp.faded_lane_strength)
    if wet and drivable is not None:
        rgb = _wet_road(rgb, x, y, drivable, hyp.wet_road_strength)
    if shadow:
        rgb = _shadows(rgb, x, y, hyp.road_shadow_strength)
    return rgb.round().clamp_(0, 255).to(image.dtype)
