"""Procedural, photometric road wear. All dimensions are in 640×360 reference pixels."""

import math
import random

import torch
import torch.nn.functional as F
from torch import Tensor

from .settings import Hyperparameters


type _CrackSegment = tuple[float, float, float, float, float, float]

_EFFECTS = (
    ("tire", "prob_tire_mark", (84, 91)),
    ("crack", "prob_asphalt_crack", (0, 0)),
    ("pothole", "prob_pothole", (43, 19)),
    ("patch", "prob_asphalt_patch", (86, 33)),
    ("seal", "prob_crack_seal", (0, 0)),
)


def road_surface_enabled(hyp: Hyperparameters) -> bool:
    return any(getattr(hyp, key) > 0 for _, key, _ in _EFFECTS)


def _soft_edge(distance: Tensor, softness: float) -> Tensor:
    """Feather a signed distance field (negative values are inside)."""
    t = (0.5 - distance / softness).clamp(0, 1)
    return t.square() * (3 - 2 * t)


def _broken_trace(y: Tensor, half_length: float) -> Tensor:
    """Feather irregular gaps rather than drawing a regular painted dash pattern."""
    gaps = torch.ones_like(y)
    for t in random.sample((-0.57, -0.15, 0.24, 0.57), random.randint(1, 3)):
        center = half_length * (t + random.uniform(-0.07, 0.07))
        gaps = gaps * (1 - _soft_edge((y - center).abs() - random.uniform(3, 10), 3.0))
    return gaps


def _tire_mark(x: Tensor, y: Tensor) -> Tensor:
    half_length = random.uniform(44, 90)
    along = (y / half_length).clamp(-1, 1)
    taper = 1 + 0.35 * along
    bend = y * random.uniform(-0.16, 0.16) + random.uniform(-16, 16) * along.square()
    offset = x - bend
    width = random.uniform(3.0, 7.0) * taper
    mark = _soft_edge(offset.abs() - width, random.uniform(1.7, 3.5))
    if random.random() < 0.6:
        second = offset - random.choice((-1, 1)) * random.uniform(12, 24) * taper
        mark = torch.maximum(mark, 0.8 * _soft_edge(second.abs() - width, 3.0))
    fade = (1 - along.abs()).mul(5).clamp(0, 1)
    if random.random() < 0.45:
        fade = fade * _broken_trace(y, half_length)
    texture = 0.83 + 0.17 * torch.sin(x * 2.1 + y * 0.41)
    tone = random.uniform(24, 49) if random.random() < 0.25 else -random.uniform(40, 78)
    return tone * mark * fade * texture


def _tapered_segments(points: list[tuple[float, float]], radii: list[float]) -> list[_CrackSegment]:
    return [(*a, *b, ra, rb) for a, b, ra, rb in zip(points[:-1], points[1:], radii[:-1], radii[1:], strict=True)]


def _sample_bare_crack() -> list[_CrackSegment]:
    """An open fissure: a thin, uneven spine with several tapered hairline forks."""
    length = random.uniform(26, 66)
    count = random.randint(11, 13)
    drift, bend = random.uniform(-11, 11), random.uniform(-12, 12)
    points = []
    for i in range(count):
        t = i / (count - 1)
        x = drift * (2 * t - 1) + bend * math.sin(t * math.pi) + random.uniform(-4.5, 4.5)
        y = length * (2 * t - 1 + random.uniform(-0.4, 0.4) / (count - 1))
        points.append((x, y))
    radii = [random.uniform(0.35, 0.95) for _ in points]
    radii[0] = radii[-1] = 0.18
    segments = _tapered_segments(points, radii)

    side = random.choice((-1, 1))
    for index in random.sample(range(2, count - 2), random.randint(2, 3)):
        ax, ay = points[index]
        reach_x = side * random.uniform(10, 25)
        reach_y = random.choice((-1, 1)) * random.uniform(8, 24)
        fork = [(ax, ay)] + [(ax + reach_x * t + random.uniform(-2.2, 2.2),
                            ay + reach_y * t + random.uniform(-2.2, 2.2)) for t in (0.25, 0.6, 1.0)]
        width = min(radii[index], random.uniform(0.35, 0.6))
        segments.extend(_tapered_segments(fork, [width, width * 0.85, width * 0.55, 0.1]))
        side = -side
    return segments


def _sample_seal() -> list[_CrackSegment]:
    """Follow a fissure with a ribbon that pools in places and tapers at the ends."""
    length = random.uniform(40, 84)
    count = random.randint(8, 11)
    drift, bend = random.uniform(-8, 8), random.uniform(-11, 11)
    radius = random.uniform(2.2, 4.5)
    pool_at, pool_width, pool_depth = random.uniform(0.2, 0.8), random.uniform(0.13, 0.23), random.uniform(0.7, 2.2)
    points, radii = [], []
    for i in range(count):
        t = i / (count - 1)
        points.append((drift * (2 * t - 1) + bend * math.sin(math.pi * t) + random.uniform(-3.5, 3.5),
                       length * (2 * t - 1 + random.uniform(-0.3, 0.3) / (count - 1))))
        pool = pool_depth * max(0, 1 - abs(t - pool_at) / pool_width)
        radii.append(radius * random.uniform(0.72, 1.12) + pool)
    radii[0] *= random.uniform(0.28, 0.52)
    radii[-1] *= random.uniform(0.28, 0.52)
    segments = _tapered_segments(points, radii)

    if random.random() < 0.4:
        index = random.randrange(2, count - 2)
        ax, ay = points[index]
        reach_x = random.choice((-1, 1)) * random.uniform(6, 17)
        reach_y = random.choice((-1, 1)) * random.uniform(6, 20)
        fork = [(ax, ay), (ax + reach_x * 0.45, ay + reach_y * 0.65), (ax + reach_x, ay + reach_y)]
        width = radii[index] * random.uniform(0.45, 0.7)
        segments.extend(_tapered_segments(fork, [width, width * 0.8, 0.4]))
    return segments


def _seal_finish(x: Tensor, y: Tensor, distance: Tensor, half_length: float) -> Tensor:
    aged = random.random() < 0.35
    # Mix fine grain and larger worn spots rather than striping the repair.
    grain = torch.sin(x * 2.31 + y * 1.87) * torch.sin(x * 1.43 - y * 2.73)
    wear = (torch.sin(x * 0.61 + y * 0.37) + torch.sin(x * 0.43 - y * 0.67 + 1.2)) * 0.5
    rough = distance + (0.58 if aged else 0.23) * grain + (0.45 if aged else 0.20) * wear
    if aged:
        rough = rough + (wear - 0.15).clamp_min(0) * 0.65
    coverage = _soft_edge(rough, 1.45)
    if aged and random.random() < 0.48:
        # Worn spots lose material irregularly without cutting clean crosswise dashes.
        ragged_y = y + 0.28 * x + 1.6 * wear + 0.6 * grain
        remaining = random.uniform(0.18, 0.42)
        coverage = coverage * (remaining + (1 - remaining) * _broken_trace(ragged_y, half_length))
    if aged:
        tone = random.uniform(30, 52) * (0.80 + 0.15 * wear + 0.12 * grain)
    else:
        tone = -random.uniform(49, 77) * (0.91 + 0.08 * wear + 0.04 * grain)
    return coverage * tone


def _crack(x: Tensor, y: Tensor, segments: list[_CrackSegment], *, filled: bool) -> Tensor:
    params = torch.tensor(segments, dtype=torch.float32, device="cpu", pin_memory=x.is_cuda)
    ax, ay, bx, by, ra, rb = params.to(x.device, non_blocking=True).T[:, :, None, None].unbind()
    dx, dy = bx - ax, by - ay
    xx, yy = x - ax, y - ay
    t = ((xx * dx + yy * dy) / (dx.square() + dy.square()).clamp_min(1e-6)).clamp(0, 1)
    radius = ra + t * (rb - ra)
    distance = (((xx - t * dx).square() + (yy - t * dy).square()).sqrt() - radius).amin(dim=0)
    if filled:
        half_length = max(max(abs(ay), abs(by)) for _, ay, _, by, _, _ in segments)
        return _seal_finish(x, y, distance, half_length)
    grain = torch.sin(x * 2.8 + y * 1.3) * torch.sin(y * 2.4 - x * 1.7)
    rough_distance = distance + 0.25 * grain
    core = _soft_edge(rough_distance, 1.1)
    contrast = random.uniform(45, 70)
    if random.random() < 0.25:
        # Flecks on the broken edges, not a bright band around the fissure.
        edge = (_soft_edge(rough_distance - 0.7, 0.9) - core).clamp_min(0)
        return 15 * edge * grain.clamp_min(0) - contrast * core
    return -contrast * core * (0.85 + 0.15 * grain)


def _pothole(x: Tensor, y: Tensor) -> Tensor:
    width, height = random.uniform(10, 28), random.uniform(4, 12)
    u, v = (x - random.uniform(-0.6, 0.6) * y) / width, y / height
    r = (u.square() + v.square()).sqrt() + 0.08 * torch.sin(u * 11 + v * 8)
    core = _soft_edge(r - 1, 0.22)
    rim = _soft_edge(r - 1.13, 0.24) - _soft_edge(r - 0.85, 0.24)
    # A shallow depression: opposing highlights and shadows, not a black blob.
    shading = (v + random.uniform(-0.6, 0.6) * u).clamp(-1, 1)
    grain = torch.sin(x * 2.7 + y * 1.3) * torch.sin(y * 2.2 - x * 1.1)
    return core * (-random.uniform(12, 25) + grain * 6) + rim * shading * random.uniform(13, 23)


def _patch(x: Tensor, y: Tensor) -> Tensor:
    width, height = random.uniform(14, 53), random.uniform(6, 24)
    u, v = (x - random.uniform(-0.8, 0.8) * y) / width, y / height
    r = (u.square().square() + v.square().square()).sqrt().sqrt()
    edge = _soft_edge(r + 0.045 * torch.sin(u * 15 + v * 12) - 1, 0.18)
    grain = torch.sin(x * 2.73 + y * 2.31) * torch.sin(y * 1.44 - x * 1.79)
    tone = random.choice((-1, -1, 1)) * random.uniform(16, 34)
    rim = _soft_edge(r - 1.02, 0.13) - _soft_edge(r - 0.92, 0.13)
    return edge * (tone + 5 * grain) - 7 * rim


def _dilate(mask: Tensor, radius: int) -> Tensor:
    horizontal = F.max_pool2d(mask, (1, 2 * radius + 1), stride=1, padding=(0, radius))
    return F.max_pool2d(horizontal, (2 * radius + 1, 1), stride=1, padding=(radius, 0))


def _road_opacity(drivable: Tensor, lanes: Tensor | None) -> Tensor:
    # Leave space along road boundaries and a wider, clean gap around lane paint.
    road = 1 - _dilate((~drivable)[None, None].float(), 5)
    if lanes is not None:
        road = road * (1 - _dilate(lanes[None, None].float(), 13))
    return F.avg_pool2d(road, 7, stride=1, padding=3)[0, 0] * drivable


def _road_luminance(image: Tensor, opacity: Tensor, y0: int, y1: int, x0: int, x1: int) -> Tensor:
    """Estimate local lighting from unedited road pixels, not paint or earlier effects."""
    radius = 4
    top, left = max(0, y0 - radius), max(0, x0 - radius)
    area = (slice(top, y1 + radius), slice(left, x1 + radius))
    weights = opacity[area]
    luminance = image[:, area[0], area[1]].float().mean(dim=0)
    values = torch.stack((weights * luminance, weights))
    weighted, support = F.avg_pool2d(values, 2 * radius + 1, stride=1, padding=radius).unbind()
    mean = torch.where(support > 0, weighted / support.clamp_min(1e-6), luminance)
    return mean[y0 - top:y1 - top, x0 - left:x1 - left]


def _light_mark_contrast(delta: Tensor, rgb: Tensor, local: Tensor) -> Tensor:
    """Light wear follows local illumination instead of adding a fixed brightness lift."""
    illumination = (local / 145).clamp(0.35, 1.0)
    headroom = ((255 - rgb.amax(dim=0)) / 64).clamp(0, 1)
    return delta.clamp_max(0) + delta.clamp_min(0) * torch.minimum(illumination, headroom)


def _near_lane_shift(
    lanes: Tensor, opacity: Tensor, xc: float, yc: float, sx: float, sy: float, *, guided: bool = False,
) -> tuple[Tensor, float]:
    """Pick a nearby interior road column away from paint, without reading CUDA scalars."""
    height, width = lanes.shape
    row = min(height - 1, int(yc))
    band = max(1, math.ceil(7 * sy))
    lane = lanes[max(0, row - band):min(height, row + band + 1)].any(dim=0)
    columns = torch.arange(width, device=lanes.device)
    distance = (columns + 0.5 - xc).abs()
    limit = (80 if guided else 56) * sx
    gap_range = (29, 48) if guided else (23, 42)
    gap = max(21 if guided else 17, round(random.uniform(*gap_range) * sx))
    left, right = columns + gap, columns - gap
    near_left = (left < width) & lane[left.clamp_max(width - 1)]
    near_right = (right >= 0) & lane[right.clamp_min(0)]
    eligible = (near_left | near_right) & (distance <= limit) & ~lane & (opacity[row] > 0.95)
    score = distance.masked_fill(~eligible, math.inf)
    # Use a fixed-size reduction and keep the result on device. No lane means no shift.
    offset = torch.where(eligible.any(), score.argmin() + 0.5 - xc, 0.0)
    return offset, limit


def _area_shift(
    drivable: Tensor, opacity: Tensor, xc: float, yc: float, sx: float, *, edge_gap: float | None,
) -> tuple[Tensor, float]:
    """Choose an eligible road center; prefer an interior edge for repair patches."""
    row = min(drivable.shape[0] - 1, int(yc))
    road = drivable[row]
    columns = torch.arange(road.numel(), device=road.device)
    shift = columns + 0.5 - xc
    limit = 80 * sx
    eligible = (opacity[row] > 0.95) & (shift.abs() <= limit)
    score = shift.abs()
    if edge_gap is not None:
        gap = max(10, round(edge_gap * sx))
        left, right = columns - gap, columns + gap
        near_left = ~road[left.clamp_min(0)] & (left >= 0)
        near_right = ~road[right.clamp_max(road.numel() - 1)] & (right < road.numel())
        score = score + (~(near_left | near_right)) * (limit + 1)
    nearest = score.masked_fill(~eligible, math.inf).argmin()
    return torch.where(eligible.any(), nearest + 0.5 - xc, 0.0), limit


def augment_road_surface(
    image: Tensor, hyp: Hyperparameters, *, drivable: Tensor, lanes: Tensor | None,
) -> Tensor:
    """Overlay road wear only on annotated road, with a gap around lane paint."""
    height, width = image.shape[-2:]
    result = image
    opacity = None
    for effect, key, (half_w, half_h) in _EFFECTS:
        probability = getattr(hyp, key)
        if probability <= 0 or random.random() >= probability:
            continue
        if opacity is None:
            opacity = _road_opacity(drivable, lanes)
        # Sample in the lower road-shaped region; opacity gates the rendered footprint.
        cy = random.uniform(0.60, 0.90)
        lane_width = 0.24 + 0.55 * (cy - 0.60)
        cx = random.uniform(0.5 - lane_width, 0.5 + lane_width)
        scale = (0.55 + 2.4 * (cy - 0.60)) * random.uniform(0.8, 1.2)
        sx, sy = width * scale / 640, height * scale / 360
        xc, yc = cx * width, cy * height
        angle = random.uniform(0, math.tau)
        line_effect = effect in {"tire", "crack", "seal"}
        # A separate stream keeps geometry guidance from changing the sampled material/shape.
        guide_rng = random.Random(angle) if hyp.prob_road_surface_guidance > 0 else None
        guided = guide_rng is not None and guide_rng.random() < hyp.prob_road_surface_guidance
        offset, extra_x = 0.0, 0.0
        if line_effect and lanes is not None:
            offset, extra_x = _near_lane_shift(lanes, opacity, xc, yc, sx, sy, guided=guided)
        stretch_x = stretch_y = 1.0
        if guided and guide_rng is not None:
            if line_effect:
                # Lengthen line-like distractors without turning bare cracks into filled bands.
                stretch_y = guide_rng.uniform(1.20, 1.48) if effect != "crack" else guide_rng.uniform(1.12, 1.30)
                stretch_x = guide_rng.uniform(0.85, 1.05) if effect != "crack" else 1.0
            else:
                gap = guide_rng.uniform(16, 29) if effect == "patch" else None
                offset, extra_x = _area_shift(drivable, opacity, xc, yc, sx, edge_gap=gap)
                if effect == "pothole":
                    stretch_x, stretch_y = guide_rng.uniform(1.35, 1.65), guide_rng.uniform(1.10, 1.30)
                else:
                    stretch_x, stretch_y = guide_rng.uniform(1.15, 1.40), guide_rng.uniform(1.05, 1.24)
            # Aim the long axis toward a nominal vanishing point. This is a
            # perspective proxy, not a lane-heading estimate; keep random poses too.
            lateral = (xc + offset - width / 2) * 640 / width
            depth = max(1.0, (cy - 0.42) * 360)
            heading = torch.atan(lateral.clamp(-depth, depth) / depth) if isinstance(lateral, Tensor) else math.atan(
                min(depth, max(-depth, lateral)) / depth)
            spread = 0.28 if effect == "crack" else 0.15
            jitter = guide_rng.uniform(-spread, spread)
            angle = jitter - heading + (math.pi / 2 if effect == "patch" else 0)
        segments = None
        if effect in {"crack", "seal"}:
            segments = _sample_seal() if effect == "seal" else _sample_bare_crack()
            # Include branches, their radius and the lighter chipped edge.
            half_w = max(max(abs(ax), abs(bx)) + max(ra, rb) for ax, _, bx, _, ra, rb in segments) + 2
            half_h = max(max(abs(ay), abs(by)) + max(ra, rb) for _, ay, _, by, ra, rb in segments) + 2
        # Bound the rotated local tile, then inverse-rotate image coordinates
        # so each effect is rasterized directly in the final orientation.
        extent_x, extent_y = half_w * stretch_x, half_h * stretch_y
        if isinstance(angle, Tensor):
            # The angle stays on-device; a rotation-independent bound avoids a sync.
            cos, sin = angle.cos(), angle.sin()
            bound_x = bound_y = math.hypot(extent_x, extent_y)
        else:
            cos, sin = math.cos(angle), math.sin(angle)
            bound_x = abs(cos) * extent_x + abs(sin) * extent_y
            bound_y = abs(sin) * extent_x + abs(cos) * extent_y
        bound_x = bound_x * sx + extra_x
        bound_y = bound_y * sy
        x0, x1 = max(0, math.floor(xc - bound_x)), min(width, math.ceil(xc + bound_x))
        y0, y1 = max(0, math.floor(yc - bound_y)), min(height, math.ceil(yc + bound_y))
        dx = (torch.arange(x0, x1, dtype=torch.float32, device=image.device)[None, :] + 0.5 - xc - offset) / sx
        dy = (torch.arange(y0, y1, dtype=torch.float32, device=image.device)[:, None] + 0.5 - yc) / sy
        x, y = (dx * cos + dy * sin) / stretch_x, (dy * cos - dx * sin) / stretch_y
        if effect == "tire":
            delta = _tire_mark(x, y)
        elif segments is not None:
            delta = _crack(x, y, segments, filled=effect == "seal")
        elif effect == "pothole":
            delta = _pothole(x, y)
        else:
            delta = _patch(x, y)
        if result is image:
            result = image.clone()
        tile = result[:, y0:y1, x0:x1]
        rgb = tile.float()
        if line_effect:
            # Limit darkening on already-dark surfaces to avoid solid black strokes.
            delta = torch.maximum(delta, -0.6 * rgb.mean(dim=0))
        if effect in {"tire", "seal"}:
            local = _road_luminance(image, opacity, y0, y1, x0, x1)
            delta = _light_mark_contrast(delta, rgb, local)
        tile.copy_((rgb + delta * opacity[y0:y1, x0:x1]).round().clamp_(0, 255).to(image.dtype))
    return result
