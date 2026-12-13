"""Training and evaluation only."""

import numpy as np

from .config import fov, project_lidar
from .ground_segmentation import segment


def object_mask(clean, p, source):
    """Include VoD classes outside the existing four-class detection head."""
    from models.two_stage_reconstruction_head.range_view.object_targets import (
        CLASS_IDS,
        load_vod_lidar_to_camera,
        object_class_map,
        vod_label_paths,
    )

    meta = {"source_relative_path": str(source)}
    mask = object_class_map(clean, p, meta) > 0
    labels_path, calib = vod_label_paths(meta)
    transform = load_vod_lidar_to_camera(calib)
    points = clean[p.nearest_original_index[p.valid], :3]
    camera = points @ transform[:3, :3].T + transform[:3, 3]
    for line in labels_path.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0] in CLASS_IDS or fields[0] == "DontCare":
            continue
        h, w, length, x, y, z, yaw = map(float, fields[8:15])
        dx, dy, dz = (camera - [x, y, z]).T
        left = np.cos(yaw) * dx - np.sin(yaw) * dz
        forward = np.sin(yaw) * dx + np.cos(yaw) * dz
        mask[p.valid] |= (
            (np.abs(left) <= w / 2) & (np.abs(forward) <= length / 2) & (dy >= -h) & (dy <= 0)
        )
    return mask


def labels(clean, valid, g, cfg, source=None):
    p = project_lidar(clean, g)
    boxed = np.zeros(g.shape, bool)
    if source is not None:
        boxed = object_mask(clean, p, source)
    mask, quality, err, _ = segment(clean, cfg)
    ground = np.zeros(g.shape, bool)
    non_ground = boxed.copy()
    confidence = np.zeros(g.shape, np.float32)
    winners = p.nearest_original_index[p.valid]
    confidence[p.valid] = quality[winners]
    ground[p.valid] = mask[winners]
    ground &= ~boxed & (confidence >= 0.12)
    non_ground[p.valid] |= err[winners] > 2 * cfg.tolerance
    unknown = p.valid & ~(non_ground | ground)
    missing = fov(g, cfg) & ~valid
    # Retain exact first-return XYZ for geometric evaluation, including beam quantisation error.
    xyz = np.zeros((*g.shape, 3), np.float32)
    xyz[p.valid] = clean[winners, :3]
    return dict(
        clean=p.range_m,
        xyz=xyz,
        intensity=p.reflectivity,
        ground=ground,
        confidence=confidence,
        add=ground & missing,
        non_ground=non_ground,
        unknown=unknown,
        no_return=~p.valid,
        boxed=boxed,
    )
