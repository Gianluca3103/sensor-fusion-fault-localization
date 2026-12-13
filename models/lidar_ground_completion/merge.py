"""First-return arbitration on calibrated angular cells."""

import numpy as np

from .config import angular_indices, backproject, project_lidar
from .voxel import reduce_cloud


def proposal(c, g, depth, probability, cut, intensity=None, fallback=False):
    eligible = c["empty"] if fallback else c["supported"]
    mask = (
        eligible
        & (depth >= g.min_range_m)
        & (depth <= g.max_range_m)
        & (probability >= cut)
        & np.isfinite(depth)
    )
    xyz = backproject(*np.nonzero(mask), depth[mask], g)
    if intensity is not None:
        xyz = np.column_stack((xyz, intensity[mask]))
    return xyz, probability[mask], mask


def fuse(
    original,
    ground,
    objects,
    g,
    ground_scores=None,
    object_scores=None,
    object_min=0.55,
    ground_min=0.0,
    forward=True,
    *,
    voxel_size=None,
    populations=(None, None, None),
    details=False,
):
    if voxel_size is not None:
        original, n0, _, _ = reduce_cloud(original, voxel_size, counts=populations[0])
        ground, n1, ground_scores, _ = reduce_cloud(
            ground, voxel_size, counts=populations[1], scores=ground_scores
        )
        objects, n2, object_scores, _ = reduce_cloud(
            objects, voxel_size, counts=populations[2], scores=object_scores
        )
        populations = (n0, n1, n2)
    occupied = project_lidar(original, g).valid.ravel()
    selected = {}
    for branch, (points, scores, minimum) in enumerate(
        ((ground, ground_scores, ground_min), (objects, object_scores, object_min)), 1
    ):
        if not len(points):
            continue
        scores = np.ones(len(points)) if scores is None else np.asarray(scores)
        if scores.shape != (len(points),) or not np.all((scores >= 0) & (scores <= 1)):
            raise ValueError("Bad confidence shape or value")
        row, col, distance, valid = angular_indices(points, g)
        ids = row * g.azimuth_bins + col
        valid &= ~occupied[ids] & (scores >= minimum) & np.isfinite(points).all(1)
        if forward:
            valid &= points[:, 0] >= 0
        for i in np.flatnonzero(valid):
            priority = (distance[i], -scores[i])
            if ids[i] not in selected or priority < selected[ids[i]][0]:
                selected[ids[i]] = (priority, branch, points[i], i)
    width = max(arr.shape[1] for arr in (original, ground, objects) if arr.ndim == 2)
    result = np.zeros((len(original) + len(selected), width), dtype=original.dtype)
    result[: len(original), : original.shape[1]] = original
    provenance = np.zeros(len(result), np.uint8)
    weights = np.ones(len(result), np.int64)
    if voxel_size is not None:
        weights[: len(original)] = populations[0]
    for i, (_, branch, point, index) in enumerate(selected.values(), len(original)):
        result[i, : len(point)] = point
        provenance[i] = branch
        if voxel_size is not None:
            weights[i] = populations[branch][index]
    meta = {}
    if voxel_size is not None:
        result, weights, _, flags = reduce_cloud(
            result, voxel_size, counts=weights, sources=1 << provenance
        )
        # 3 denotes a mixed voxel. The flags retain every constituent source.
        provenance = np.array([0, 0, 1, 3, 2, 3, 3, 3], np.uint8)[flags]
        meta = dict(population=weights, source_flags=flags, voxel_size=np.asarray(voxel_size))
    if details:
        return result, provenance, meta
    return result, provenance
