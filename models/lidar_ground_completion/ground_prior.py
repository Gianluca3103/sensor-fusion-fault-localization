"""Geometry and inference. No target, annotation or object branch inputs."""

import numpy as np

from .config import backproject, fov, project_lidar
from .ground_segmentation import segment


def intersections(g, terrain, empty):
    depth = np.zeros(g.shape, np.float32)
    confidence = np.zeros_like(depth)
    if terrain is None:
        return depth, confidence
    cfg = terrain.cfg
    directions = g.ray_directions().astype(float)
    limit = min(cfg.radius, g.max_range_m)
    if cfg.method == "global":
        a, b, c = terrain.plane
        denominator = directions @ np.array([-a, -b, 1.0])
        r = np.divide(c, denominator, where=denominator < -1e-4, out=np.zeros_like(denominator))
        rows, cols = np.nonzero(empty)
        ranges = r[rows, cols]
    else:
        # Share the terrain profile along each azimuth across all laser rows.
        horizontal = np.linalg.norm(directions[..., :2], axis=-1)
        unit = directions[0, :, :2] / horizontal[0, :, None]
        rho = np.linspace(0, limit, int(np.ceil(limit / cfg.step)) + 1)
        profile = terrain.sample(unit[:, None, :] * rho[None, :, None])
        candidates = []
        for i in np.flatnonzero(empty.any(1)):
            cols = np.flatnonzero(empty[i])
            ray = directions[i, cols]
            tangent = ray[:, 2] / horizontal[i, cols]
            signed = tangent[:, None] * rho - profile[cols]
            crosses = (signed[:, :-1] >= 0) & (signed[:, 1:] <= 0)
            valid, j = np.nonzero(crosses)
            if not len(j):
                continue
            col = cols[valid]
            lo, hi = rho[j], rho[j + 1]
            for _ in range(12):
                mid = (lo + hi) / 2
                above = tangent[valid] * mid > terrain.sample(unit[col] * mid[:, None])
                lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
            candidates.append((np.full_like(col, i), col, (lo + hi) / (2 * horizontal[i, col])))
        if not candidates:
            return depth, confidence
        rows, cols, ranges = (np.concatenate(a) for a in zip(*candidates, strict=True))
    valid = (ranges >= g.min_range_m) & (ranges <= limit)
    rows, cols, ranges = rows[valid], cols[valid], ranges[valid]
    rays = directions[rows, cols]
    xy = rays[:, :2] * ranges[:, None]
    slope = (
        terrain.sample(xy + 0.05 * rays[:, :2]) - terrain.sample(xy - 0.05 * rays[:, :2])
    ) / 0.1
    stability = slope - rays[:, 2]
    score = (
        terrain.confidence(xy)
        * np.clip(stability / 0.12, 0, 1)
        * (stability > 0.005)
        * (np.abs(slope) <= cfg.max_slope + 0.001)
    )
    # Candidate brackets are ordered near to far within each ray.
    accepted = np.flatnonzero((score >= cfg.min_confidence) & (score > 0))
    _, first = np.unique(rows[accepted] * g.azimuth_bins + cols[accepted], return_index=True)
    picked = accepted[first]
    depth[rows[picked], cols[picked]] = ranges[picked]
    confidence[rows[picked], cols[picked]] = score[picked]
    return depth, confidence


def condition(points, g, cfg, fault=None):
    if points.ndim != 2 or points.shape[1] < 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite LiDAR [N,>=3]")
    p = project_lidar(points, g)
    mask, quality, _, terrain = segment(points, cfg)
    observed = np.zeros(g.shape, bool)
    observed[p.valid] = mask[p.nearest_original_index[p.valid]]
    empty = fov(g, cfg) & ~p.valid
    prior, score = intersections(g, terrain, empty)
    if fault is None:
        fault = np.zeros(g.shape, np.float32)
    if fault.shape != g.shape or not np.all((fault >= 0) & (fault <= 1)):
        raise ValueError("Expected independent per-ray probabilities")
    return dict(
        range_m=p.range_m,
        valid=p.valid,
        intensity=p.reflectivity,
        ground=observed,
        prior=prior,
        supported=prior > 0,
        confidence=score,
        fault=fault.astype(np.float32),
        empty=empty,
        point_ground=mask,
        point_quality=quality,
        planes=np.array(terrain.fits if terrain else []).reshape(-1, 8),
        prior_xyz=backproject(*np.nonzero(prior), prior[prior > 0], g),
    )


def features(c, g, direct=False):
    channels = [
        c["range_m"] / g.max_range_m,
        c["valid"],
        np.log1p(c["intensity"].clip(0)) / np.log(256.0),
        *g.ray_directions().transpose(2, 0, 1),
        c["ground"],
        c["prior"] / g.max_range_m,
        c["supported"],
        c["confidence"],
        c["fault"],
    ]
    result = np.stack(channels).astype(np.float32)
    if direct:
        result[7:10] = 0
    return result
