"""Apply a single centroid grid to complete LiDAR clouds before detector evaluation."""

import argparse
from pathlib import Path

import numpy as np

from models.lidar_ground_completion.voxel import centroids, grid


def convert(path, dest, size):
    if path.suffix == ".bin":
        points = np.fromfile(path, dtype="<f4").reshape(-1, 4)
    elif path.suffix == ".npy":
        points = np.load(path, allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as data:
            points = data["points"]
    averaged = centroids(points, size)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".bin":
        averaged.astype("<f4").tofile(dest)
    elif path.suffix == ".npy":
        np.save(dest, averaged)
    else:
        np.savez_compressed(dest, points=averaged, voxel_size=size)
    return len(points), len(averaged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    roles = ("clean", "faulty", "ground", "object", "combined")
    for role in roles:
        parser.add_argument(
            "--" + role, type=Path, required=True, help="A complete scan or a directory of scans"
        )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voxel-size", nargs=3, type=float, default=[0.2, 0.2, 0.2])
    args = parser.parse_args()
    size = grid(args.voxel_size)
    sources = {key: getattr(args, key).resolve() for key in roles}
    dest = args.output.resolve()
    for path in sources.values():
        if path == dest or path.is_relative_to(dest) or dest.is_relative_to(path):
            parser.error("Use a separate output directory")
        if not path.exists():
            parser.error(f"Missing input: {path}")
    for key, path in sources.items():
        scans = sorted(path.rglob("*")) if path.is_dir() else [path]
        scans = [f for f in scans if f.is_file() and f.suffix in (".bin", ".npy", ".npz")]
        if not scans:
            parser.error(f"No scans in {path}")
        before = after = 0
        for scan in scans:
            relative = scan.relative_to(path) if path.is_dir() else scan.name
            a, b = convert(scan, dest / key / relative, size)
            before += a
            after += b
        print(f"{key} | {len(scans)} scans | {before:,} returns -> {after:,} centroids")


if __name__ == "__main__":
    main()
