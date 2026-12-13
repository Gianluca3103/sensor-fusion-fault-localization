"""Controlled ray-traced sloping crossroads with a vehicle and a missing sector. No dataset writes."""

import argparse
from pathlib import Path

import numpy as np

from models.lidar_ground_completion.config import RangeGeometry, Surface
from models.lidar_ground_completion.evaluate import Predictor
from models.lidar_ground_completion.ground_prior import condition
from models.lidar_ground_completion.visualization import render


class Crossing:
    def __init__(self):
        self.rows = [{"frame": "SYNTHETIC CROSSROADS"}]
        self.settings = {"mode": "synthetic"}
        self.surface = Surface()
        # Explicit toy geometry. Never used with VoD samples.
        angles = np.r_[np.arange(-24, -12, 0.75), np.arange(-12, 1.0, 0.4)]
        self.g = RangeGeometry(tuple(np.radians(angles)), 960, 0.5, 55, np.pi, -np.pi / 2)
        u = self.g.ray_directions().astype(float)
        # 6% grade and a cross street from x=11 to x=19.
        r = 1.65 / np.maximum(0.06 * u[..., 0] - u[..., 2], 1e-6)
        x, y, _ = (r[..., None] * u).transpose(2, 0, 1)
        asphalt = (np.abs(y) < 4) | ((x > 11) & (x < 19))
        r = np.where(asphalt, r, r * (1.49 / 1.65))
        # Vertical face of a car at x=9 metres, partially inside the dropout.
        car = 9 / np.maximum(u[..., 0], 1e-6)
        hit = (np.abs(car * u[..., 1] - 1) < 1.1) & (car * u[..., 2] > -1.11) & (car < r)
        r[hit] = car[hit]
        xyz = (r[..., None] * u).astype(np.float32)
        valid = r < 36
        gap = np.abs(np.arctan2(u[..., 1], u[..., 0])) < 0.34
        faulty = xyz[valid & ~gap]
        self.inputs = dict(points=faulty, **condition(faulty, self.g, self.surface))
        self.targets = dict(
            clean_points=xyz[valid], xyz=xyz, no_return=~valid, add=valid & gap & ~hit
        )
        # A separate, deliberately offset mock object proposal, independent of target rays.
        face = u * (8.95 / np.maximum(u[..., 0], 1e-6))[..., None]
        vehicle = face[(np.abs(face[..., 1] - 1.05) < 1.0) & (face[..., 2] > -1.05)]
        self.objects = dict(objects=vehicle, scores=np.full(len(vehicle), 0.95))

    def read(self, index, inputs=True):
        return self.inputs if inputs else self.targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scene = Crossing()
    render(
        scene,
        0,
        [("geometric", Predictor(scene.g), 0.15)],
        args.output / "synthetic_crossing",
        scene.objects,
    )


if __name__ == "__main__":
    main()
