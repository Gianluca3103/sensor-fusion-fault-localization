"""Export held-out LiDAR ground additions for the Stage II fusion evaluator."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

from models.lidar_ground_completion.cache import (
    atomic,
    build,
    fingerprint,
    save_json,
    sources,
)
from models.lidar_ground_completion.config import digest
from models.lidar_ground_completion.data import Frames
from models.lidar_ground_completion.evaluate import Predictor
from models.lidar_ground_completion.merge import proposal
from models.lidar_ground_completion.model import GroundNet
from models.lidar_ground_completion.voxel import centroids


def best_compatible_checkpoint(root, frames):
    ranked = []
    for path in sorted(root.glob("*/best_ground_iou.ckpt")):
        saved = torch.load(path, map_location="meta", weights_only=True)
        if saved.get("settings") != frames.settings or saved.get("validation") != frames.identity:
            continue
        score = float(saved["metrics"]["geometry"]["iou"])
        if math.isfinite(score):
            ranked.append((score, int(saved["epoch"]), path))
    if not ranked:
        raise ValueError(f"No best ground IoU checkpoint matches the validation cache under {root}")
    return max(ranked)[2]


def inference_frames(validation, split, source_paths, scratch, data_root):
    """Prepare a missing split from faulty returns and the frozen input geometry."""
    save_json(scratch / "settings.json", validation.settings)
    key = digest(validation.settings)
    params = SimpleNamespace(voxel_size=validation.settings.get("voxel_size"),
                             output=scratch, fault_map_root=None, inputs_only=True, data_root=data_root)
    rows = [build((path, split, validation.g, validation.surface, key, params))
            for path in tqdm(source_paths, desc=f"LiDAR ground inputs {split}", unit="frame")]
    save_json(scratch / (split + ".json"), rows)
    return Frames(scratch, split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "stage2-cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    checkpoint_options = parser.add_mutually_exclusive_group(required=True)
    checkpoint_options.add_argument("--checkpoint", type=Path)
    checkpoint_options.add_argument("--best-run-root", type=Path,
                                    help="Select by saved validation IoU among matching runs")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--inference-cache", type=Path,
                        help="Build missing split inputs from the frozen validation geometry here")
    parser.add_argument("--frame-ids", nargs="+", help="Export just these validation frames")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    validation = Frames(args.cache, "val")
    try:
        path = args.checkpoint or best_compatible_checkpoint(args.best_run_root, validation)
    except ValueError as error:
        parser.error(str(error))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["settings"] != validation.settings or checkpoint["validation"] != validation.identity:
        parser.error("The ground checkpoint and validation cache differ")
    if validation.settings["independent_fault"]:
        parser.error("This export expects the Stage II LiDAR cache without external fault maps")
    raw_frames = {path.stem: path for path in sources(args.stage2_cache, args.split)}
    if args.split == "val":
        frames = validation
    elif (args.cache / (args.split + ".json")).is_file():
        frames = Frames(args.cache, args.split)
    elif args.inference_cache:
        frames = inference_frames(validation, args.split, list(raw_frames.values()),
                                  args.inference_cache / args.split, args.stage2_cache)
    else:
        parser.error(f"Missing ground inputs for {args.split}. Provide --inference-cache.")
    ids = [row["frame"] for row in frames.rows]
    if len(set(ids)) != len(ids) or set(ids) != set(raw_frames):
        parser.error("The ground and Stage II frame lists differ")
    index = {frame: i for i, frame in enumerate(ids)}
    selected = args.frame_ids or ids
    if len(set(selected)) != len(selected) or not set(selected).issubset(index):
        parser.error("Provide unique frame IDs belonging to the selected split")

    cfg = checkpoint["config"]
    device = torch.device(args.device)
    net = GroundNet(frames.g, cfg).to(device)
    net.load_state_dict(checkpoint["model"])
    steps = cfg.get("steps", 8)
    predictor = Predictor(frames.g, net, checkpoint["stats"], steps, checkpoint["seed"])
    threshold = checkpoint["metrics"]["geometry"]["threshold"]
    key = digest(frames.settings)
    meta = dict(
        split=args.split, frame_ids=selected, epoch=checkpoint["epoch"],
        threshold=threshold, checkpoint=str(path), checkpoint_sha256=fingerprint(path),
        steps=steps, fault_manifest_sha256=fingerprint(
            args.stage2_cache / "partial_loss_faults" / args.split / "manifest.json"),
        voxel_size=frames.settings.get("voxel_size"),
        coordinate_frame="lidar",
        provenance="frozen_inference",
    )
    source = args.output / "source.json"
    if source.is_file() and json.loads(source.read_text()) != meta:
        parser.error("Ground output directory belongs to another checkpoint or split")
    resumable = source.is_file()
    save_json(source, meta)
    print(f"LiDAR ground checkpoint {path} | epoch {checkpoint['epoch']} | threshold {threshold:g}",
          flush=True)
    for frame in tqdm(selected, desc="LiDAR ground additions", unit="frame"):
        i = index[frame]
        row = frames.rows[i]
        if row["source"] != digest([key, args.split, fingerprint(raw_frames[frame]), None]):
            raise ValueError(f"{frame} ground inputs came from a different faulty scan")
        destination = args.output / (frame + ".npz")
        if resumable and destination.is_file():
            continue
        c = frames.read(
            i,
            keys=[
                "range_m",
                "valid",
                "intensity",
                "ground",
                "prior",
                "supported",
                "confidence",
                "fault",
                "empty",
            ],
        )
        depth, probability, _ = predictor(c, i)
        xyz, _, _ = proposal(
            c, frames.g, depth, probability, threshold, fallback=predictor.fallback
        )
        xyz = centroids(xyz, frames.settings.get("voxel_size"))
        atomic(destination, lambda f: np.savez_compressed(f, xyz=xyz))
    save_json(args.output / "manifest.json", meta)


if __name__ == "__main__":
    main()
