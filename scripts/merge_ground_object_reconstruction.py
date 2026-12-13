"""Merge two independent sets of return proposals exported as NPZ."""

import argparse
from pathlib import Path

import numpy as np

from models.lidar_ground_completion.config import RangeGeometry
from models.lidar_ground_completion.merge import fuse
from models.lidar_ground_completion.voxel import add_arguments, options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("geometry", "faulty", "ground", "objects", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--object-min", type=float, default=0.55)
    parser.add_argument("--include-rear", action="store_true")
    add_arguments(parser)
    args = parser.parse_args()
    size = options(args)
    with np.load(args.ground) as ground, np.load(args.objects) as objects:
        for data in (ground, objects):
            if "voxel_size" in data:
                stored = data["voxel_size"].tolist()
                if size is not None and not np.allclose(stored, size):
                    parser.error("Use matching voxel sizes for both branches")
                size = stored
        xyz, source, extra = fuse(
            np.load(args.faulty),
            ground["ground"],
            objects["objects"],
            RangeGeometry.from_json(args.geometry),
            ground.get("scores"),
            objects.get("scores"),
            object_min=args.object_min,
            forward=not args.include_rear,
            voxel_size=size,
            details=True,
            populations=(None, ground.get("ground_population"), objects.get("object_population")),
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output, points=xyz, provenance=source, **extra)


if __name__ == "__main__":
    main()
