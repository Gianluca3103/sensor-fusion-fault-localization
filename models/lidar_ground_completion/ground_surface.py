"""Bounded-influence fits and continuous height interpolation over a surface lattice."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree


def robust(points, cfg):
    if len(points) < cfg.min_inliers:
        return None
    x = np.column_stack((points[:, :2], np.ones(len(points))))
    z = points[:, 2]
    w = np.ones(len(z))
    for _ in range(6):
        plane, _, rank, _ = np.linalg.lstsq(x * w[:, None], z * w, rcond=None)
        if rank < 3:
            return None
        err = x @ plane - z
        w = 1 / np.sqrt(1 + (err / cfg.tolerance) ** 2)
    ok = np.abs(err) <= cfg.tolerance
    if ok.sum() < cfg.min_inliers or np.linalg.norm(plane[:2]) > cfg.max_slope:
        return None
    spread = np.linalg.eigvalsh(np.cov(points[ok, :2].T))[0]
    rms = np.sqrt(np.mean(err[ok] ** 2))
    quality = (
        min(1.0, ok.sum() / (2 * cfg.min_inliers))
        * min(1.0, max(0.0, spread) / 0.35)
        * np.exp(-rms / cfg.tolerance)
    )
    return plane, quality, int(ok.sum()), rms


@dataclass
class Terrain:
    plane: np.ndarray
    fits: list
    grid: np.ndarray
    quality: np.ndarray
    offset: int
    cfg: object
    support: cKDTree

    def sample(self, xy, confidence=False):
        coords = np.asarray(xy).reshape(-1, 2).T / self.cfg.spacing + self.offset
        image = self.quality if confidence else self.grid
        return map_coordinates(image, coords, order=1, mode="nearest").reshape(xy.shape[:-1])

    def confidence(self, xy):
        distance = self.support.query(xy)[0]
        return self.sample(xy, True) * np.maximum(0.0, 1 - distance / self.cfg.extrapolation)


def surface(points, cfg):
    # Limit the contribution of very dense near-field beams.
    _, idx = np.unique(np.floor(points[:, :2] / 0.25), axis=0, return_index=True)
    cloud = points[idx]
    fit = robust(cloud, cfg)
    if fit is None:
        return None
    global_plane, q, n, rms = fit
    tree = cKDTree(cloud[:, :2])
    offset = int(np.ceil(cfg.radius / cfg.spacing)) + 1
    grid = np.arange(-offset, offset + 1) * cfg.spacing
    x, y = np.meshgrid(grid, grid, indexing="ij")
    nodes = np.column_stack((x.ravel(), y.ravel()))
    fits = []
    if cfg.method == "local":
        for point, neighbors in zip(nodes, tree.query_ball_point(nodes, cfg.support), strict=False):
            if len(neighbors) < cfg.min_inliers:
                continue
            local = robust(cloud[neighbors], cfg)
            if local and local[1] > 0.02:
                a, quality, count, residual = local
                fits.append((*point, *a, quality, count, residual))
    z = nodes @ global_plane[:2] + global_plane[2]
    confidence = np.full(len(z), q)
    if fits:
        # Project nearby tangent planes to each lattice node and downweight disagreement.
        patches = np.asarray(fits)
        dist, k = cKDTree(patches[:, :2]).query(nodes, k=list(range(1, min(6, len(fits)) + 1)))
        neighbors = patches[k]
        heights = (neighbors[..., 2:4] * nodes[:, None]).sum(-1) + neighbors[..., 4]
        weights = neighbors[..., 5] / (1 + (dist / cfg.spacing) ** 2) ** 2
        weights /= weights.sum(1, keepdims=True)
        z = (weights * heights).sum(1)
        disagreement = (weights * np.abs(heights - z[:, None])).sum(1)
        confidence = (
            (weights * neighbors[..., 5]).sum(1)
            * np.exp(-disagreement / 0.22)
            * np.exp(-np.maximum(dist[:, 0] - cfg.spacing, 0) / cfg.support)
        )
    else:
        fits.append((0.0, 0.0, *global_plane, q, n, rms))
    return Terrain(
        global_plane, fits, z.reshape(x.shape), confidence.reshape(x.shape), offset, cfg, tree
    )
