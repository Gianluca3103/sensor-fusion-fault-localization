"""Read existing VoD artifacts, with separate input and supervision stores."""

import argparse
import hashlib
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .config import VERSION, RangeGeometry, Surface, audit, digest
from .ground_prior import condition
from .targets import labels
from .voxel import add_arguments, centroids, options, reduce_cloud


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with temp.open("wb") as stream:
            writer(stream)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, obj):
    atomic(path, lambda f: f.write(json.dumps(obj, indent=2, allow_nan=False).encode()))


def read_fault(path, split):
    if path.suffix == ".bin":
        return np.fromfile(path, np.float32).reshape(-1, 4), dict(frame_id=path.stem, split=split)
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(d["metadata_json"].item())
        if meta["split"] != split or meta["frame_id"] != path.stem.split("_")[0]:
            raise ValueError(f"Fault identity mismatch {path}")
        if "faulty_lidar_points" in d:
            if not meta.get("range_view_full_scan"):
                raise ValueError("Legacy BEV crop cannot be read as a full scan")
            return d["faulty_lidar_points"], meta
        x = d["points_bytes"]
        if (
            meta["encoding"] != "xyz_float32_byte_shuffle_v1"
            or x.dtype != np.uint8
            or x.shape != (4, meta["retained_points"] * 3)
        ):
            raise ValueError(f"Invalid Stage II XYZ {path}")
        return np.ascontiguousarray(x.T).reshape(-1).view(np.float32).reshape(-1, 3), meta


def sources(root, split):
    partial = root / "partial_loss_faults" / split
    if partial.is_dir():
        manifest = json.loads((partial / "manifest.json").read_text())
        paths = sorted([*partial.glob("*.npz"), *partial.glob("*.bin")])
        if manifest["split"] != split or sorted(manifest["frame_ids"]) != [p.stem for p in paths]:
            raise ValueError("Stage II split differs from manifest")
    else:
        paths = sorted((root / split).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No {split} faults under {root}")
    return paths


def estimate(root, output, bins, beams):
    """Optional proxy for smoke tests only. Never read a clean frame."""
    from scripts.fit_vod_lidar_rays import fit_beam_elevations

    paths = sources(root, "train")
    hist, edges = np.zeros(4000), np.linspace(-28.0, 12.0, 4001)
    for i in np.linspace(0, len(paths) - 1, min(64, len(paths)), dtype=int):
        xyz = read_fault(paths[i], "train")[0][:, :3]
        p = xyz[xyz[:, 0] > 0]
        hist += np.histogram(np.degrees(np.arctan2(p[:, 2], np.hypot(*p[:, :2].T))), edges)[0]
    angles = fit_beam_elevations(
        hist, edges, beams=beams, min_separation_deg=0.2, smoothing_deg=0.035
    )
    g = RangeGeometry(tuple(np.radians(angles)), bins, 0.5, 120.0, np.pi, -np.pi / 2)
    if output.exists():
        raise FileExistsError(output)
    save_json(output, dict(**asdict(g), geometry_mode="estimated_faulty_train_peaks_unverified"))


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def current(path, signature):
    try:
        with np.load(path, allow_pickle=False) as data:
            return str(data["signature"]) == signature
    except (OSError, KeyError, ValueError):
        return False


def build(job):
    path, split, g, cfg, key, args = job
    points, meta = read_fault(path, split)
    size = getattr(args, "voxel_size", None)
    points, population, _, _ = reduce_cloud(points, size)
    frame = meta["frame_id"]
    name = path.stem + ".npz"
    fault_path = args.fault_map_root / split / name if args.fault_map_root else None
    sig = digest([key, split, fingerprint(path), fingerprint(fault_path) if fault_path else None])
    dest = args.output / "inputs" / split / name
    if not current(dest, sig):
        fault = None
        if fault_path:
            with np.load(fault_path) as data:
                fault = data["fault_probability"]
        fields = condition(points, g, cfg, fault)
        if size is not None:
            fields["population"] = population
        atomic(dest, lambda f: np.savez_compressed(f, signature=sig, points=points, **fields))
    fault_type = meta.get("fault", meta.get("fault_type", "unknown"))
    if path.parent.parent.name == "partial_loss_faults":
        manifest = json.loads((path.parent / "manifest.json").read_text())
        expected = manifest["frame_faults"][frame]
        if path.suffix == ".npz" and (
            expected != fault_type
            or meta.get("source_manifest_sha256") != manifest["source_manifest_sha256"]
        ):
            raise ValueError(f"Stale partial-loss source for {frame}")
        fault_type = expected
    severity = str(meta.get("severity", fault_type.split("_")[-1]))
    row = dict(
        name=name,
        frame=frame,
        source=sig,
        fault=fault_type,
        severity=severity,
        audit=audit(points, g),
    )
    if args.inputs_only:
        return row
    if args.vod_root:
        partition = "testing" if split == "test" else "training"
        source = args.vod_root / "lidar" / partition / "velodyne" / (frame + ".bin")
    else:
        source = Path(meta.get("source_relative_path", ""))
    clean_path = (
        args.data_root / "fixed_frames" / split / "clean_lidar" / (frame + ".pt")
        if (args.data_root / "partial_loss_faults").exists()
        else source
    )
    files = [clean_path]
    if not args.without_boxes:
        files += [
            source.parent.parent / folder / (frame + ".txt") for folder in ("label_2", "calib")
        ]
    target_sig = digest([sig, *map(fingerprint, files)])
    dest_label = args.output / "targets" / split / name
    if not current(dest_label, target_sig):
        if clean_path.suffix == ".pt":
            import torch

            payload = torch.load(clean_path, map_location="cpu", weights_only=True)
            if payload["frame_id"] != frame:
                raise ValueError(clean_path)
            clean = payload["points"].numpy()
        else:
            clean = np.fromfile(clean_path, np.float32).reshape(-1, 4)
        clean = centroids(clean, size)
        with np.load(dest) as d:
            y = labels(clean, d["valid"], g, cfg, None if args.without_boxes else source)
        atomic(
            dest_label,
            lambda f: np.savez_compressed(
                f, signature=target_sig, clean_points=clean, has_intensity=clean.shape[1] > 3, **y
            ),
        )
    row["target"] = target_sig
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data-root", "geometry", "output", "vod-root", "surface", "fault-map-root"):
        p.add_argument("--" + key, type=Path, required=key in ("data-root", "geometry", "output"))
    p.add_argument("--split", nargs="+", choices=["train", "val", "test"], default=["train", "val"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--inputs-only", action="store_true")
    p.add_argument("--without-boxes", action="store_true")
    p.add_argument("--estimate-rows", type=int, help="Explicit unverified faulty-train peak proxy")
    p.add_argument("--azimuth-bins", type=int, default=2048)
    add_arguments(p)
    args = p.parse_args()
    args.voxel_size = options(args)
    if args.estimate_rows and not args.geometry.exists():
        estimate(args.data_root, args.geometry, args.azimuth_bins, args.estimate_rows)
    if args.output.resolve() == args.data_root.resolve():
        p.error("Supply a separate ground cache output")
    if args.inputs_only and (args.output / "targets").exists():
        p.error("Use a separate directory for an inference-only cache")
    meta = json.loads(args.geometry.read_text())
    mode = meta.get("geometry_mode", "supplied")
    if mode.startswith("uniform_angular"):
        p.error("Uniform virtual bins cannot stand in for calibrated beams")
    g = RangeGeometry.from_json(args.geometry)
    cfg = Surface(**(json.loads(args.surface.read_text()) if args.surface else {}))
    settings = dict(
        version=VERSION,
        geometry=asdict(g),
        mode=mode,
        surface=asdict(cfg),
        geometry_hash=fingerprint(args.geometry),
        surface_hash=digest(asdict(cfg)),
        independent_fault=bool(args.fault_map_root),
    )
    if args.voxel_size is not None:
        settings["voxel_size"] = args.voxel_size
    key = digest(settings)
    config_path = args.output / "settings.json"
    if config_path.exists() and digest(json.loads(config_path.read_text())) != key:
        raise ValueError(
            "Geometry, surface or preprocessing changed. Supply a separate output directory."
        )
    save_json(config_path, settings)
    taken = {}
    for split in ("train", "val", "test"):
        manifest = args.output / (split + ".json")
        if split not in args.split and manifest.exists():
            taken.update({r["frame"]: split for r in json.loads(manifest.read_text())})
    for split in args.split:
        paths = sources(args.data_root, split)[: args.limit]
        if (args.data_root / "partial_loss_faults").exists() and not args.inputs_only:
            src = args.data_root / "fixed_frames" / split / "manifest.json"
            faults = json.loads(
                (args.data_root / "partial_loss_faults" / split / "manifest.json").read_text()
            )
            if faults["source_manifest_sha256"] != fingerprint(src):
                raise ValueError("Fault cache and fixed LiDAR manifest differ")
        if not paths:
            raise ValueError("Empty split")
        for path in paths:
            frame = path.stem.split("_")[0]
            if taken.setdefault(frame, split) != split:
                raise ValueError("Frame shared by two splits: " + frame)
        if args.vod_root:
            official = set(
                (args.vod_root / "lidar" / "ImageSets" / (split + ".txt")).read_text().split()
            )
            if not {path.stem.split("_")[0] for path in paths} <= official:
                raise ValueError("Unofficial VoD split assignment")
        jobs = [(path, split, g, cfg, key, args) for path in paths]
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            iterator = pool.map(build, jobs) if args.workers else map(build, jobs)
            records = list(tqdm(iterator, total=len(paths), desc=split))
        save_json(args.output / (split + ".json"), records)
        audits = [r["audit"] for r in records]
        assigned = sum(r["assigned"] for r in audits)
        errors = [r["p95_m"] for r in audits if r["p95_m"] is not None]
        print(
            mode,
            g.shape,
            "assigned",
            assigned,
            "of",
            sum(r["points"] for r in audits),
            "collisions",
            sum(r["collisions"] for r in audits),
            "median frame p95 (m)",
            float(np.median(errors)) if errors else None,
        )
