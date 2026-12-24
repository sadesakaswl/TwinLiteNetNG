import math
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from torchvision.io import write_png

from twinlitenetng.data import BDD100K, LABEL_SIZE, PADDING, PAD_ROWS, RawBDD100K, prepare_cuda_batch, prepare_sample
from twinlitenetng.road_surface import (
    _area_shift, _crack, _light_mark_contrast, _near_lane_shift, _patch, _road_luminance, _road_opacity,
    _sample_bare_crack, _sample_seal,
)
from twinlitenetng.road_visibility import augment_road_visibility
from twinlitenetng.settings import Hyperparameters

ROAD_EFFECTS = ("prob_tire_mark", "prob_asphalt_crack", "prob_pothole", "prob_asphalt_patch", "prob_crack_seal")
PLAIN = Hyperparameters(prob_perspective=0, prob_hsv=0, prob_flip=0, prob_bilateral=0,
                        prob_gaussian=0, prob_crop=0, prob_road_shadow=0, prob_wet_road=0, prob_faded_lane=0,
                        prob_road_surface_guidance=0,
                        **dict.fromkeys(ROAD_EFFECTS, 0.0))
ALL = replace(PLAIN, **dict.fromkeys(ROAD_EFFECTS, 1.0))


class RoadSurfaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.image = torch.full((3, *LABEL_SIZE), 128, dtype=torch.uint8)
        self.da = torch.full((1, *LABEL_SIZE), 255, dtype=torch.uint8)
        self.ll = torch.zeros_like(self.da)
        self.ll[:, :, 320:324] = 255

    def test_each_effect_changes_rgb_but_not_targets_or_padding(self) -> None:
        masks = self.da, self.ll
        baseline, targets = prepare_sample(self.image, masks, PLAIN, True, task="both")
        for name in ROAD_EFFECTS:
            with self.subTest(effect=name):
                random.seed(17)
                image, actual = prepare_sample(self.image, masks, replace(PLAIN, **{name: 1.0}), True, task="both")
                self.assertEqual(image.dtype, torch.uint8)
                self.assertTrue((image != baseline).any())
                self.assertTrue((self.image == 128).all())  # No mutation of the decoded photo.
                self.assertTrue((image[:, :PAD_ROWS] == PADDING).all())
                self.assertTrue((image[:, -PAD_ROWS:] == PADDING).all())
                for got, expected in zip(actual, targets, strict=True):
                    torch.testing.assert_close(got, expected)

    def test_every_effect_can_rotate_without_changing_its_shape(self) -> None:
        uniform = random.uniform
        cy = 0.70
        lane_width = 0.24 + 0.55 * (cy - 0.60)
        center_and_scale = {(0.60, 0.90): cy, (0.5 - lane_width, 0.5 + lane_width): 0.5, (0.8, 1.2): 1.0}
        for effect in ROAD_EFFECTS:
            with self.subTest(effect=effect):
                hyp = replace(PLAIN, **{effect: 1.0})
                tiles = []
                for angle in (0.0, math.pi / 2):
                    fixed = {**center_and_scale, (0, math.tau): angle}

                    def sample(a: float, b: float) -> float:
                        return fixed[(a, b)] if (a, b) in fixed else uniform(a, b)

                    random.seed(61)
                    with patch("twinlitenetng.road_surface.random.uniform", side_effect=sample):
                        photo, _ = prepare_sample(self.image, (self.da,), hyp, True, task="DA")
                    y, x, r = round(cy * LABEL_SIZE[0]) + PAD_ROWS, LABEL_SIZE[1] // 2, 80
                    tiles.append(photo[:, y - r:y + r, x - r:x + r])
                self.assertTrue((tiles[0] != 128).any())
                self.assertFalse(torch.equal(tiles[0], tiles[1]))
                torch.testing.assert_close(torch.rot90(tiles[0], -1, (-2, -1)), tiles[1], atol=1, rtol=0)

    def test_line_contrast_is_visible_on_gray_but_bounded_on_dark_asphalt(self) -> None:
        for effect in ("prob_tire_mark", "prob_asphalt_crack", "prob_crack_seal"):
            with self.subTest(effect=effect):
                hyp = replace(PLAIN, **{effect: 1.0})
                for shade in (128, 24):
                    random.seed(42)
                    source = torch.full_like(self.image, shade)
                    photo, _ = prepare_sample(source, (self.da,), hyp, True, task="DA")
                    min_shade = photo[:, PAD_ROWS:-PAD_ROWS].min().item()
                    if shade == 128:
                        self.assertGreaterEqual(shade - min_shade, 25)
                    else:
                        self.assertGreaterEqual(min_shade, round(0.4 * shade))
                        self.assertLess(min_shade, shade)

    def test_tire_marks_and_seals_can_also_leave_light_traces(self) -> None:
        for effect in ("prob_tire_mark", "prob_crack_seal"):
            with self.subTest(effect=effect):
                random.seed(61)
                hyp = replace(PLAIN, **{effect: 1.0})
                with patch("twinlitenetng.road_surface.random.random", return_value=0):
                    photo, _ = prepare_sample(self.image, (self.da,), hyp, True, task="DA")
                self.assertGreaterEqual(photo[:, PAD_ROWS:-PAD_ROWS].max().item() - 128, 20)

    def test_light_wear_follows_unedited_road_lighting(self) -> None:
        rgb = torch.full((3, 16, 32), 64, dtype=torch.uint8)
        rgb[:, :, 13:15] = 255  # Excluded lane paint must not brighten the local estimate.
        rgb[:, :, 16:] = 160
        opacity = torch.ones((16, 32))
        opacity[:, 13:16] = 0
        local = _road_luminance(rgb, opacity, 4, 12, 8, 24)
        torch.testing.assert_close(local[:, :4], torch.full((8, 4), 64.0))
        torch.testing.assert_close(local[:, -4:], torch.full((8, 4), 160.0))
        torch.testing.assert_close(local, _road_luminance(rgb, opacity, 0, 16, 0, 32)[4:12, 8:24])

        contrast = torch.full_like(local, 48)
        tile = rgb[:, 4:12, 8:24].float()
        light = _light_mark_contrast(contrast, tile, local)
        self.assertLess(light[:, 0].max(), light[:, -1].min())
        self.assertFalse(light[:, 5:7].any())  # No positive lift in saturated channels.
        torch.testing.assert_close(_light_mark_contrast(-contrast, tile, local), -contrast)

    def test_seal_width_varies_smoothly_at_joins_and_tapers_at_ends(self) -> None:
        saw_fork = False
        for seed in range(8):
            with self.subTest(seed=seed):
                random.seed(seed)
                segments = _sample_seal()
                trunk_end = next((i for i in range(1, len(segments)) if segments[i - 1][2:4] != segments[i][:2]),
                                 len(segments))
                trunk = segments[:trunk_end]
                for a, b in zip(trunk[:-1], trunk[1:], strict=True):
                    self.assertEqual(a[5], b[4])
                widths = [segment[4] for segment in trunk[1:]]
                self.assertLess(max(trunk[0][4], trunk[-1][5]), min(widths))
                self.assertGreater(max(widths) - min(widths), 0.4)
                if trunk_end < len(segments):
                    saw_fork = True
                    fork = segments[trunk_end:]
                    self.assertEqual(fork[0][5], fork[1][4])
                    self.assertLess(fork[-1][5], fork[0][4])
        self.assertTrue(saw_fork)

    def test_bare_crack_has_tapered_forks_and_a_thinner_footprint_than_repairs(self) -> None:
        random.seed(17)
        segments = _sample_bare_crack()
        chain_starts = [i for i in range(1, len(segments)) if segments[i - 1][2:4] != segments[i][:2]]
        self.assertIn(len(chain_starts), (2, 3))
        self.assertLessEqual(len(segments), 21)
        trunk_vertices = {segment[2:4] for segment in segments[:chain_starts[0]]}
        for start, end in zip(chain_starts, [*chain_starts[1:], len(segments)], strict=True):
            self.assertIn(segments[start][:2], trunk_vertices)
            self.assertLess(segments[end - 1][5], segments[start][4])

        coords = torch.arange(-90, 91, dtype=torch.float32)
        x, y = coords[None, :], coords[:, None]
        with patch("twinlitenetng.road_surface.random.random", return_value=0):
            bare = _crack(x, y, segments, filled=False)
        self.assertGreater(bare.max().item(), 0)  # Occasional light edge flecks, not a filled trace.
        self.assertLess(bare.max().item(), 15)
        seal = _crack(x, y, _sample_seal(), filled=True)
        patch_texture = _patch(x, y)
        widths = [(delta.abs() > 10).sum(dim=1) for delta in (bare, seal, patch_texture)]
        bare_width, seal_width, patch_width = [width[width > 0].float().mean().item() for width in widths]
        self.assertLess(bare_width, seal_width)
        self.assertLess(seal_width, patch_width)

    def test_lane_shift_uses_nearby_drivable_background_or_falls_back(self) -> None:
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        for device in devices:
            with self.subTest(device=device):
                lane = torch.zeros((40, 100), dtype=torch.bool, device=device)
                lane[:, 40] = True
                road = torch.zeros_like(lane)
                road[:, 41:] = True
                empty = torch.zeros_like(lane)
                sync_mode = torch.cuda.get_sync_debug_mode() if device == "cuda" else None
                try:
                    if sync_mode is not None:
                        torch.cuda.set_sync_debug_mode("error")
                    opacity = _road_opacity(road, lane)
                    with patch("twinlitenetng.road_surface.random.uniform", return_value=24):
                        shift, _ = _near_lane_shift(lane, opacity, 38.5, 20, 1, 1)
                        unguided, _ = _near_lane_shift(empty, opacity, 38.5, 20, 1, 1)
                finally:
                    if sync_mode is not None:
                        torch.cuda.set_sync_debug_mode(sync_mode)
                self.assertEqual(shift.item(), 26)  # Column 64, away from paint and inside the road.
                self.assertEqual(unguided.item(), 0)

    def test_drivable_mask_limits_effects(self) -> None:
        self.da[:, :, :320] = 0
        masks = (self.da,)
        baseline, _ = prepare_sample(self.image, masks, PLAIN, True, task="DA")
        random.seed(17)
        image, _ = prepare_sample(self.image, masks, ALL, True, task="DA")
        self.assertTrue((image[:, :, 320:] != baseline[:, :, 320:]).any())
        torch.testing.assert_close(image[:, :, :320], baseline[:, :, :320])
        empty, _ = prepare_sample(self.image, (torch.zeros_like(self.da),), ALL, True, task="DA")
        torch.testing.assert_close(empty, baseline)

    def test_effects_leave_a_gap_at_road_and_lane_boundaries(self) -> None:
        self.da[:, :, :192] = 0
        masks = self.da, self.ll
        baseline, targets = prepare_sample(self.image, masks, PLAIN, True, task="both")
        for name in ROAD_EFFECTS:
            with self.subTest(effect=name):
                random.seed(61)
                actual, labels = prepare_sample(self.image, masks, replace(PLAIN, **{name: 1.0}), True, task="both")
                changed = (actual != baseline).any(dim=0)
                self.assertTrue(changed.any())
                self.assertFalse(changed[:, :194].any())
                self.assertFalse(changed[:, 310:334].any())
                for got, ref in zip(labels, targets, strict=True):
                    torch.testing.assert_close(got, ref)

    def test_guided_patches_prefer_an_inner_road_edge(self) -> None:
        road = torch.zeros((50, 180), dtype=torch.bool)
        road[:, 30:150] = True
        opacity = _road_opacity(road, None)
        xc = 90.5
        patch_shift, limit = _area_shift(road, opacity, xc, 25, 1, edge_gap=20)
        center_shift, _ = _area_shift(road, opacity, xc, 25, 1, edge_gap=None)
        self.assertEqual(center_shift.item(), 0)
        self.assertGreater(abs(patch_shift.item()), 25)
        self.assertLessEqual(abs(patch_shift.item()), limit)
        self.assertTrue(road[25, int(xc + patch_shift.item())])

    def test_guided_geometry_respects_road_and_paint_masks(self) -> None:
        self.da[:, :, :192] = 0
        masks = self.da, self.ll
        for effect in ROAD_EFFECTS:
            with self.subTest(effect=effect):
                hyp = replace(PLAIN, **{effect: 1.0}, prob_road_surface_guidance=1)
                random.seed(61)
                img, labels = prepare_sample(self.image, masks, hyp, True, task="both")
                guided_state = random.getstate()
                random.seed(61)
                original_pose, _ = prepare_sample(self.image, masks, replace(hyp, prob_road_surface_guidance=0),
                                                  True, task="both")
                self.assertEqual(random.getstate(), guided_state)
                self.assertFalse(torch.equal(img, original_pose))
                changed = (img[:, PAD_ROWS:-PAD_ROWS] != self.image).any(0)
                self.assertTrue(changed.any())
                self.assertFalse((changed & ~self.da[0].bool()).any())
                self.assertFalse(changed[:, 310:334].any())
                for target, ref in zip(labels, masks, strict=True):
                    torch.testing.assert_close(target[1].bool(), ref[0].bool(), atol=0, rtol=0)

    def test_visibility_effects_change_only_rgb_and_respect_their_regions(self) -> None:
        image = self.image.clone()
        image[:, self.ll[0].bool()] = 224
        self.da[:, :, :192] = 0
        masks = self.da, self.ll
        original, targets = prepare_sample(image, masks, PLAIN, True, task="both")
        for effect in ("prob_road_shadow", "prob_wet_road", "prob_faded_lane"):
            with self.subTest(effect=effect):
                random.seed(17)
                actual, labels = prepare_sample(image, masks, replace(PLAIN, **{effect: 1.0}), True, task="both")
                before, after = original[:, PAD_ROWS:-PAD_ROWS], actual[:, PAD_ROWS:-PAD_ROWS]
                changed = (after != before).any(0)
                paint = self.ll[0].bool()
                self.assertTrue((changed & paint).any())
                if effect == "prob_wet_road":
                    self.assertFalse((changed & ~self.da[0].bool()).any())
                elif effect == "prob_faded_lane":
                    self.assertFalse((changed & ~paint).any())
                    self.assertTrue((after[:, paint] > 128).all())  # Leave residual paint.
                    self.assertTrue((paint & ~changed).any())  # Leave intact stretches.
                else:
                    self.assertTrue((changed & ~self.da[0].bool()).any())
                for got, ref in zip(labels, targets, strict=True):
                    torch.testing.assert_close(got, ref)
                self.assertTrue((actual[:, :PAD_ROWS] == PADDING).all())
                self.assertTrue((actual[:, -PAD_ROWS:] == PADDING).all())

    def test_visibility_effects_without_required_masks_are_noops(self) -> None:
        hyp = replace(PLAIN, prob_wet_road=1, prob_faded_lane=1)
        self.assertIs(augment_road_visibility(self.image, hyp, drivable=None, lanes=None), self.image)
        empty = torch.zeros_like(self.da[0], dtype=torch.bool)
        actual = augment_road_visibility(self.image, hyp, drivable=empty, lanes=empty)
        torch.testing.assert_close(actual, self.image, atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_visibility_effects_match_cuda_without_host_sync(self) -> None:
        image = self.image.clone()
        image[:, self.ll[0].bool()] = 224
        batch = [("sample", image.pin_memory(), (self.da.pin_memory(), self.ll.pin_memory()))]
        hyp = replace(PLAIN, prob_road_shadow=1, prob_wet_road=1, prob_faded_lane=1)
        random.seed(17)
        _, expected, labels = prepare_cuda_batch(batch, "cpu", hyp, True, task="both")
        mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            random.seed(17)
            _, actual, targets = prepare_cuda_batch(batch, "cuda", hyp, True, task="both")
        finally:
            torch.cuda.set_sync_debug_mode(mode)
        torch.testing.assert_close(actual.cpu(), expected, atol=1, rtol=0)
        for got, ref in zip(targets, labels, strict=True):
            torch.testing.assert_close(got.cpu(), ref, atol=0, rtol=0)

    def test_validation_ignores_enabled_effects(self) -> None:
        masks = self.da, self.ll
        before = random.getstate()
        hyp = replace(ALL, prob_road_shadow=1, prob_wet_road=1, prob_faded_lane=1)
        image, targets = prepare_sample(self.image, masks, hyp, False, task="both")
        self.assertEqual(random.getstate(), before)
        baseline, expected = prepare_sample(self.image, masks, PLAIN, False, task="both")
        torch.testing.assert_close(image, baseline)
        for got, ref in zip(targets, expected, strict=True):
            torch.testing.assert_close(got, ref)

    def test_ll_training_uses_da_only_for_placement_and_skips_wear_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for folder, tensor in (("images", self.image), ("lane_line_annotations", self.ll)):
                path = root / folder / "train" / "sample.png"
                path.parent.mkdir(parents=True)
                write_png(tensor, str(path))
            _, baseline, (label,) = BDD100K(root, "train", "LL", PLAIN)[0]
            _, clean, (target,) = BDD100K(root, "train", "LL", ALL)[0]
            torch.testing.assert_close(clean, baseline)
            torch.testing.assert_close(target, label)

            road = root / "drivable_area_annotations" / "train" / "sample.png"
            road.parent.mkdir(parents=True)
            self.da[:, :, :320] = 0
            write_png(self.da, str(road))
            dataset = BDD100K(root, "train", "LL", ALL)
            random.seed(17)
            _, image, (target,) = dataset[0]
            self.assertTrue((image != baseline).any())
            torch.testing.assert_close(image[:, :, :320], baseline[:, :, :320])
            torch.testing.assert_close(target, label)

            road.unlink()  # A missing file in an existing folder keeps the raw mask count fixed.
            _, _, masks = RawBDD100K(root, "train", "LL", ALL)[0]
            self.assertEqual(len(masks), 2)
            self.assertFalse(masks[1].any())
            _, clean, (target,) = dataset[0]
            torch.testing.assert_close(clean, baseline)
            torch.testing.assert_close(target, label)

    def test_auxiliary_road_mask_flips_with_the_photo(self) -> None:
        self.da[:, :, :320] = 0
        plain = replace(PLAIN, prob_flip=1)
        effects = replace(ALL, prob_flip=1)
        baseline, (label,) = prepare_sample(self.image, (self.ll,), plain, True, task="LL")
        random.seed(17)
        image, (target,) = prepare_sample(self.image, (self.ll, self.da), effects, True, task="LL")
        self.assertTrue((image != baseline).any())
        torch.testing.assert_close(image[:, :, 320:], baseline[:, :, 320:])
        torch.testing.assert_close(target, label)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_surface_effects_on_cuda_without_host_sync(self) -> None:
        device = torch.device("cuda")
        cases = (("both", (self.da, self.ll)), ("LL", (self.ll, self.da)), ("LL", (self.ll, torch.zeros_like(self.da))))
        hyp = replace(ALL, prob_road_surface_guidance=1)
        for task, masks in cases:
            with self.subTest(task=task):
                batch = [("sample", self.image.pin_memory(), tuple(mask.pin_memory() for mask in masks))]
                random.seed(17)
                _, expected, labels = prepare_cuda_batch(batch, "cpu", hyp, True, task=task)
                sync_mode = torch.cuda.get_sync_debug_mode()
                try:
                    torch.cuda.set_sync_debug_mode("error")
                    random.seed(17)
                    _, image, targets = prepare_cuda_batch(batch, device, hyp, True, task=task)
                finally:
                    torch.cuda.set_sync_debug_mode(sync_mode)
                torch.testing.assert_close(image.cpu(), expected, atol=1, rtol=0)
                for got, ref in zip(targets, labels, strict=True):
                    torch.testing.assert_close(got.cpu(), ref)
