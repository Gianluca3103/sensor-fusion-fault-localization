"""Common optional preprocessing for ground training, branch exports and detector inputs."""

import numpy as np


def add_arguments(parser):
    parser.add_argument(
        "--voxel-average", action="store_true", help="One centroid per occupied voxel"
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        nargs=3,
        metavar=("DX", "DY", "DZ"),
        help="Voxel dimensions in metres. Also enables averaging.",
    )


def grid(size):
    value = np.asarray(size, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all() or (value <= 0).any():
        raise ValueError("Voxel size must contain three finite positive dimensions")
    return value


def options(args):
    if args.voxel_size is not None:
        return grid(args.voxel_size).tolist()
    return [0.2, 0.2, 0.2] if args.voxel_average else None


def reduce_cloud(points, size, *, counts=None, scores=None, sources=None):
    """Take a population-weighted mean. Source flags use bits 1/2/4 for measured/ground/object."""
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] < 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite [N,>=3] LiDAR points")
    n = len(points)
    if counts is None:
        counts = np.ones(n, dtype=np.int64)
    else:
        counts = np.asarray(counts)
        if counts.shape != (n,) or counts.dtype.kind not in "iu" or (counts <= 0).any():
            raise ValueError("Provide one positive integer population per input point")
    if scores is not None:
        scores = np.asarray(scores)
        if scores.shape != (n,) or not np.all((scores >= 0) & (scores <= 1)):
            raise ValueError("Expected one probability per point")
    if sources is not None:
        sources = np.asarray(sources, dtype=np.uint8)
        if sources.shape != (n,):
            raise ValueError("Expected one provenance flag per point")
    if size is None:
        return points, counts, scores, sources
    spacing = grid(size)
    coords = np.floor(points[:, :3].astype(np.float64) / spacing)
    if (np.abs(coords) >= 2**63).any():
        raise ValueError("Coordinates exceed supported voxel index range")
    keys = np.ascontiguousarray(coords.astype(np.int64)).view("V24").ravel()
    _, first, groups = np.unique(keys, return_index=True, return_inverse=True)
    total = np.zeros(len(first), dtype=np.int64)
    np.add.at(total, groups, counts)

    def mean(values):
        return (
            np.bincount(groups, weights=values.astype(float) * counts, minlength=len(first)) / total
        )

    # Extra sensor attributes (e.g. ring id) are categorical, so retain the first contributor.
    out = points[first].astype(np.result_type(points.dtype, np.float32))
    for k in range(min(points.shape[1], 4)):
        out[:, k] = mean(points[:, k])
    if sources is not None:
        flags = np.zeros(len(first), dtype=np.uint8)
        np.bitwise_or.at(flags, groups, sources)
        sources = flags
    return out, total, None if scores is None else mean(scores), sources


def centroids(points, size):
    return points if size is None else reduce_cloud(points, size)[0]
