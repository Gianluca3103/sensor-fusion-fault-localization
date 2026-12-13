import hashlib
import json
from dataclasses import dataclass

import numpy as np

from models.two_stage_reconstruction_head.range_view.geometry import (
    RangeGeometry,
    backproject,
    project_lidar,
)
from models.two_stage_reconstruction_head.range_view.geometry import (
    angular_indices as angular_indices,
)

VERSION = 3


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def geometry(data):
    return RangeGeometry(**{**data, "beam_elevations_rad": tuple(data["beam_elevations_rad"])})


@dataclass(frozen=True)
class Surface:
    method: str = "local"
    spacing: float = 3.0
    support: float = 5.0
    min_inliers: int = 12
    max_slope: float = 0.28
    extrapolation: float = 12.0
    tolerance: float = 0.13
    radius: float = 60.0
    step: float = 0.5
    min_confidence: float = 0.015
    forward: bool = True
    half_angle_deg: float = 90.0

    def __post_init__(self):
        if (
            not 0 < self.half_angle_deg <= 90
            or self.method not in ("global", "local")
            or self.min_inliers < 3
            or min(
                self.spacing,
                self.support,
                self.max_slope,
                self.extrapolation,
                self.tolerance,
                self.radius,
                self.step,
            )
            <= 0
            or not 0 <= self.min_confidence <= 1
        ):
            raise ValueError("Invalid surface settings")


def fov(g, cfg):
    rays = g.ray_directions()
    return (
        np.abs(np.arctan2(rays[..., 1], rays[..., 0])) <= np.deg2rad(cfg.half_angle_deg)
        if cfg.forward
        else np.ones(g.shape, bool)
    )


def audit(points, g):
    p = project_lidar(points, g)
    i = p.point_valid
    xyz = backproject(
        p.point_row[i],
        p.point_col[i],
        np.clip(np.linalg.norm(points[i, :3], axis=1), g.min_range_m, g.max_range_m),
        g,
    )
    errors = np.linalg.norm(xyz - points[i, :3], axis=1)
    return dict(
        points=len(i),
        assigned=int(i.sum()),
        collisions=int(i.sum() - p.valid.sum()),
        p95_m=float(np.percentile(errors, 95)) if len(errors) else None,
    )
