"""Export held-out LiDAR ground additions for the Stage II fusion evaluator."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from models.lidar_ground_completion.cache import atomic, fingerprint, save_json, sources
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "stage2-cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    checkpoint_options = parser.add_mutually_exclusive_group(required=True)
    checkpoint_options.add_argument("--checkpoint", type=Path)
    checkpoint_options.add_argument("--best-run-root", type=Path,
                                    help="Select by saved validation IoU among matching runs")
    parser.add_argument("--frame-ids", nargs="+", help="Export just these validation frames")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    frames = Frames(args.cache, "val")
    try:
        path = args.checkpoint or best_compatible_checkpoint(args.best_run_root, frames)
    except ValueError as error:
        parser.error(str(error))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["settings"] != frames.settings or checkpoint["validation"] != frames.identity:
        parser.error("The ground checkpoint and validation cache differ")
    if frames.settings["independent_fault"]:
        parser.error("This export expects the Stage II LiDAR cache without external fault maps")
    raw_frames = {path.stem: path for path in sources(args.stage2_cache, "val")}
    ids = [row["frame"] for row in frames.rows]
    if len(set(ids)) != len(ids) or set(ids) != set(raw_frames):
        parser.error("The ground and Stage II validation frame lists differ")
    index = {frame: i for i, frame in enumerate(ids)}
    selected = args.frame_ids or ids
    if len(set(selected)) != len(selected) or not set(selected).issubset(index):
        parser.error("Provide unique frame IDs belonging to the validation split")

    cfg = checkpoint["config"]
    device = torch.device(args.device)
    net = GroundNet(frames.g, cfg).to(device)
    net.load_state_dict(checkpoint["model"])
    steps = cfg.get("steps", 8)
    predictor = Predictor(frames.g, net, checkpoint["stats"], steps, checkpoint["seed"])
    threshold = checkpoint["metrics"]["geometry"]["threshold"]
    key = digest(frames.settings)
    print(f"LiDAR ground checkpoint {path} | epoch {checkpoint['epoch']} | threshold {threshold:g}",
          flush=True)
    for frame in tqdm(selected, desc="LiDAR ground additions", unit="frame"):
        i = index[frame]
        row = frames.rows[i]
        if row["source"] != digest([key, "val", fingerprint(raw_frames[frame]), None]):
            raise ValueError(f"{frame} ground inputs came from a different faulty scan")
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
        atomic(args.output / (frame + ".npz"), lambda f: np.savez_compressed(f, xyz=xyz))

    save_json(
        args.output / "manifest.json",
        dict(
            split="val",
            frame_ids=selected,
            epoch=checkpoint["epoch"],
            threshold=threshold,
            checkpoint=str(path),
            steps=steps,
            fault_manifest_sha256=fingerprint(
                args.stage2_cache / "partial_loss_faults/val/manifest.json"
            ),
            voxel_size=frames.settings.get("voxel_size"),
        ),
    )


if __name__ == "__main__":
    main()
