import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from models.lidar_ground_completion.cache import atomic, current
from models.lidar_ground_completion.config import (
    RangeGeometry,
    Surface,
    audit,
)
from models.lidar_ground_completion.evaluate import Predictor
from models.lidar_ground_completion.ground_prior import (
    condition,
    features,
    intersections,
)
from models.lidar_ground_completion.ground_surface import surface
from models.lidar_ground_completion.losses import add_classification_loss, objective
from models.lidar_ground_completion.merge import fuse
from models.lidar_ground_completion.metrics import select, sweep
from models.lidar_ground_completion.model import GroundNet
from models.lidar_ground_completion.targets import labels


class AddLossTests(unittest.TestCase):
    def test_distance_ramp_is_continuous_and_linear_after_20_m(self):
        ranges = torch.tensor([5, 10, 15, 20, 25, 30, 40, 60, 45, 50.0], requires_grad=True)
        logits = torch.zeros(10, requires_grad=True)
        positive = torch.tensor([False] * 8 + [True, False])
        negative = torch.tensor([True] * 8 + [False, False])
        cfg = {"negative_distance_slopes": [0.05, 0.075]}
        loss = add_classification_loss(logits, positive, negative, ranges, cfg)
        loss.backward()
        weights = torch.tensor([1.0, 1.0, 1.25, 1.5, 1.875, 2.25, 3.0, 4.5])
        torch.testing.assert_close(logits.grad[:8], weights / 32.0)
        torch.testing.assert_close(logits.grad[8:], torch.tensor([-0.25, 0.0]))
        self.assertIsNone(ranges.grad)

    def test_distance_weights_apply_only_to_labeled_negatives(self):
        ranges = torch.tensor([5, 10, 20, 40, 45, 50.0], requires_grad=True)
        logits = torch.zeros(6, requires_grad=True)
        positive = torch.tensor([False, False, False, False, True, False])
        negative = torch.tensor([True, True, True, True, False, False])
        cfg = {"negative_distance_weights": [1.0, 1.5, 2.0, 3.0]}
        loss = add_classification_loss(logits, positive, negative, ranges, cfg)
        loss.backward()
        torch.testing.assert_close(
            logits.grad, torch.tensor([1.0 / 16, 1.5 / 16, 2.0 / 16, 3.0 / 16, -0.25, 0.0])
        )
        self.assertIsNone(ranges.grad)
        baseline = add_classification_loss(logits, positive, negative, ranges, {})
        torch.testing.assert_close(baseline, torch.tensor(2.0).log())
        empty = torch.zeros_like(positive)
        torch.testing.assert_close(
            add_classification_loss(logits, empty, empty, ranges, cfg), torch.tensor(0.0)
        )


class VoxelTests(unittest.TestCase):
    def test_xyz_intensity_negative_cells_and_disabled(self):
        from models.lidar_ground_completion.voxel import centroids, reduce_cloud

        x = np.array(
            [[-0.1, 0.01, 0.1, 3], [-0.05, 0.03, 0.3, 9], [0.05, 0.03, 0.1, 2]], np.float32
        )
        size = [0.2, 0.2, 0.4]
        out, n, scores, _ = reduce_cloud(x, size, scores=[0.3, 0.7, 0.9])
        self.assertEqual(len(out), 2)
        i = np.argmin(out[:, 0])
        np.testing.assert_allclose(out[i], [-0.075, 0.02, 0.2, 6])
        self.assertEqual(n[i], 2)
        self.assertAlmostEqual(scores[i], 0.5)
        self.assertIs(centroids(x, None), x)
        np.testing.assert_array_equal(out, centroids(out, size))
        self.assertEqual(centroids(x[:0, :3], size).shape, (0, 3))
        for bad in ([0, 1, 1], [1, -1, 1], [1, 1, np.nan]):
            with self.assertRaises(ValueError):
                centroids(x, bad)

    def test_population_weighted_fusion(self):
        from models.lidar_ground_completion.voxel import reduce_cloud

        g = RangeGeometry((0.0,), 2048, 0.1, 20.0, 1.0, -0.5, max_beam_error_rad=0.1)
        original = np.tile(np.array([[2.03, 0.01, 0.0, 10.0]]), (10, 1))
        ground = np.array([[2.08, 0.06, 0.0, 20.0], [2.12, 0.08, 0.0, 30.0]])
        objects = np.array([[2.15, 0.17, 0.0, 80.0]])
        size = [0.2, 0.2, 0.2]
        raw = np.vstack([original, ground, objects])
        for points, weights in ((original, None), reduce_cloud(original, size)[:2]):
            merged, src, meta = fuse(
                points,
                ground,
                objects,
                g,
                voxel_size=size,
                populations=(weights, None, None),
                details=True,
            )
            self.assertEqual(len(merged), 1)
            np.testing.assert_allclose(merged[0], raw.mean(axis=0))
            self.assertEqual(src.tolist(), [3])
            self.assertEqual(meta["source_flags"].tolist(), [7])
            self.assertEqual(meta["population"].tolist(), [13])

    def test_detector_all_five_clouds(self):
        import sys

        from scripts.voxel_average_lidar import main

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "frame.bin"
            pts = np.array([[1.01, 0.0, 0.0, 3.0], [1.09, 0.0, 0.0, 7.0]], dtype=np.float32)
            pts.tofile(path)
            argv = ["voxel_average_lidar", "--output", str(Path(d) / "out")]
            names = ["clean", "faulty", "ground", "object", "combined"]
            for name in names:
                argv.extend(["--" + name, str(path)])
            with patch.object(sys, "argv", argv):
                main()
            for name in names:
                result = np.fromfile(Path(d) / "out" / name / path.name, np.float32)
                np.testing.assert_allclose(result, pts.mean(0))
            np.testing.assert_array_equal(np.fromfile(path, np.float32), pts.ravel())


class GroundTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.g = RangeGeometry(
            tuple(np.radians([-23, -20, -17, -15, -13, -11, -10, -9, -8, -7, -6, -5, 0, 2])),
            161,
            0.5,
            50.0,
            2.4,
            -1.2,
        )
        self.cfg = Surface(radius=40)
        self.ray = self.g.ray_directions()
        self.clean = self.road()
        self.faulty = self.clean[np.abs(self.clean[:, 1]) > 0.3 * self.clean[:, 0]]

    def road(self, slope=0):
        r = self.ray[:-2]
        return (r * (-1.65 / (r[..., 2] - slope * r[..., 0]))[..., None]).reshape(-1, 3)

    def test_flat_gap_observations_and_ray_round_trip(self):
        self.assertLess(audit(self.clean, self.g)["p95_m"], 1e-4)
        for method in ("global", "local"):
            c = condition(self.faulty, self.g, Surface(method=method))
            self.assertTrue(c["supported"][:-2, 80].any())
            self.assertFalse(c["supported"][-2:].any())
            self.assertFalse((c["valid"] & c["supported"]).any())
            np.testing.assert_allclose(c["prior_xyz"][:, 2], -1.65, atol=0.001)
            self.assertEqual(features(c, self.g).shape, (11, *self.g.shape))
            self.assertFalse(features(c, self.g, True)[7:10].any())

    def test_incline_and_piecewise(self):
        for slope in (0.06, -0.025):
            p = self.road(slope)
            c = condition(p[np.abs(p[:, 1]) > 0.2 * p[:, 0]], self.g, self.cfg)
            x, _, z = c["prior_xyz"].T
            self.assertGreater(len(x), 90)
            np.testing.assert_allclose(z, -1.65 + x * slope, atol=0.003)
        x, y = np.mgrid[1:26:0.3, -12:12:0.3]
        z = -1.65 + 0.08 * np.maximum(x - 10, 0)
        terrain = surface(np.stack((x, y, z), -1).reshape(-1, 3), self.cfg)
        np.testing.assert_allclose(
            terrain.sample(np.array([[6, 0], [20, 0]])), [-1.65, -0.85], atol=0.08
        )
        depth, _ = intersections(self.g, terrain, np.ones(self.g.shape, bool))
        # An uphill road intersects the horizontal beam at x = 10 + 1.65/.08.
        self.assertAlmostEqual(float(depth[-2, 80]), 30.625, delta=0.15)
        self.assertFalse(depth[-1].any())

    def test_abstain_and_unsupported_recall(self):
        c = condition(self.clean[:0], self.g, self.cfg)
        self.assertFalse(c["supported"].any())
        y = labels(self.clean, c["valid"], self.g, self.cfg)
        rows = sweep(c, y, self.g, Predictor(self.g)(c), False)
        self.assertGreater(rows[0, 2], 0)
        self.assertEqual(select(rows)[0]["recall"], 0.0)

    def test_survivors_and_arbitration(self):
        orig = np.column_stack((self.faulty, np.arange(len(self.faulty))))
        points = np.vstack([self.ray[4, 80] * 10, self.ray[5, 80] * 10, orig[0, :3]])
        obj = points[:2] * 0.8
        out, src = fuse(orig, points, obj, self.g, object_scores=np.array([0.85, 0.1]))
        np.testing.assert_array_equal(out[: len(orig)], orig)
        np.testing.assert_array_equal(src[-2:], [2, 1])
        np.testing.assert_allclose(out[-2, :3], obj[0])
        self.assertEqual(len(orig) + 2, len(out))

    def test_labels_exclude_object_and_cannot_change_inputs(self):
        c = condition(self.faulty, self.g, self.cfg)
        before = features(c, self.g)
        with patch(
            "models.lidar_ground_completion.targets.object_mask",
            return_value=np.ones(self.g.shape, dtype=bool),
        ):
            y = labels(self.clean, c["valid"], self.g, self.cfg, "not-read")
            self.assertFalse(y["add"].any())
        with patch("builtins.open", side_effect=AssertionError("unexpected file access")):
            after = condition(self.faulty, self.g, self.cfg)
        np.testing.assert_array_equal(before, features(after, self.g))
        np.testing.assert_array_equal(c["supported"], after["supported"])

    def test_cache_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cache.npz"
            atomic(p, lambda f: np.savez(f, signature="one"))
            self.assertTrue(current(p, "one"))
            self.assertFalse(current(p, "two"))

    def test_partial_cache_with_no_supervision_or_radar(self):
        from argparse import Namespace

        from models.lidar_ground_completion.cache import build

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "partial_loss_faults" / "train" / "00001.npz"
            path.parent.mkdir(parents=True)
            manifest = dict(
                frame_faults={"00001": "partial_loss_30"}, source_manifest_sha256="hash"
            )
            (path.parent / "manifest.json").write_text(json.dumps(manifest))
            meta = dict(
                frame_id="00001",
                split="train",
                fault_type="partial_loss_30",
                encoding="xyz_float32_byte_shuffle_v1",
                retained_points=len(self.faulty),
                source_manifest_sha256="hash",
            )
            raw = self.faulty.astype(np.float32).view(np.uint8).reshape(-1, 4).T
            np.savez(path, points_bytes=raw, metadata_json=json.dumps(meta))
            args = Namespace(output=root / "derived", fault_map_root=None, inputs_only=True)
            job = (path, "train", self.g, self.cfg, "settings", args)
            first = build(job)
            dest = args.output / "inputs" / "train" / path.name
            stamp = dest.stat().st_mtime_ns
            self.assertEqual(build(job), first)
            self.assertEqual(dest.stat().st_mtime_ns, stamp)
            with np.load(dest) as inputs:
                np.testing.assert_array_equal(inputs["points"], self.faulty)
                self.assertFalse({"clean", "target", "add", "boxed"} & set(inputs.files))
            self.assertNotEqual(build((*job[:4], "other", args))["source"], first["source"])
            self.assertFalse((args.output / "targets").exists())

    def test_circle_seam_and_fov(self):
        c = condition(self.faulty, self.g, Surface(half_angle_deg=10))
        angle = np.arctan2(self.ray[..., 1], self.ray[..., 0])
        self.assertFalse(c["empty"][np.abs(angle) > np.deg2rad(10)].any())
        self.assertFalse(c["fault"].any())
        self.assertTrue(
            condition(self.faulty, self.g, self.cfg, np.ones(self.g.shape))["fault"].all()
        )

    def test_disconnected_far_support(self):
        cfg = Surface(extrapolation=0.25)
        c = condition(self.faulty, self.g, cfg)
        self.assertFalse(c["supported"][:, 80].any())
        self.assertFalse(c["confidence"][:, 80].any())

    def test_heads_empty_loss_and_seed(self):
        c = condition(self.faulty, self.g, self.cfg)
        y = labels(self.clean, c["valid"], self.g, self.cfg)
        stats = {"mean": 0.0, "std": 0.25, "pool": [-0.8, 0.1, 0.7]}
        for kind in ("direct", "residual", "x0", "epsilon"):
            net = GroundNet(self.g, dict(kind=kind, width=8, self_condition=True, dropout=0))
            fields = dict(
                features=features(c, self.g, net.direct),
                observed=c["ground"],
                measured=c["range_m"],
                height=y["xyz"][..., 2],
                has_intensity=np.array(True),
                **{k: c[k] for k in ("empty", "supported", "prior")},
                **{
                    k: y[k]
                    for k in ("intensity", "add", "clean", "non_ground", "no_return", "ground")
                },
            )
            b = {k: torch.as_tensor(v)[None] for k, v in fields.items()}
            terms = objective(net, b, stats)
            self.assertTrue(torch.isfinite(terms["total"]))
            terms["total"].backward()
            for name in ("add", "depth", "intensity"):
                grad = getattr(net, name).weight.grad
                self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0, (kind, name))
            b["add"] = torch.zeros_like(b["add"])
            self.assertTrue(torch.isfinite(objective(net, b, stats)["total"]))
            if net.diffusion:
                model = Predictor(self.g, net, stats, 4)
                result = model(c)
                np.testing.assert_array_equal(result[0], model(c)[0])
                model.seed += 1
                np.testing.assert_array_equal(result[1], model(c)[1])

    def test_full_circle_and_fallback(self):
        g = RangeGeometry(self.g.beam_elevations_rad, 33, 0.5, 50.0, 2 * np.pi)
        net = GroundNet(g, dict(kind="residual", width=8, fallback=True))
        c = condition(self.faulty, g, self.cfg)
        result = Predictor(g, net)(c)
        self.assertEqual(result[0].shape, g.shape)
        self.assertTrue(np.isfinite(result[0]).all())
