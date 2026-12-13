"""Export held-out LiDAR ground additions for the Stage II fusion evaluator."""

import argparse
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "stage2-cache", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    frames = Frames(args.cache, "val")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["settings"] != frames.settings or checkpoint["validation"] != frames.identity:
        parser.error("The ground checkpoint and validation cache differ")
    if frames.settings["independent_fault"]:
        parser.error("This export expects the Stage II LiDAR cache without external fault maps")
    raw_frames = {path.stem: path for path in sources(args.stage2_cache, "val")}
    ids = [row["frame"] for row in frames.rows]
    if len(set(ids)) != len(ids) or set(ids) != set(raw_frames):
        parser.error("The ground and Stage II validation frame lists differ")

    cfg = checkpoint["config"]
    device = torch.device(args.device)
    net = GroundNet(frames.g, cfg).to(device)
    net.load_state_dict(checkpoint["model"])
    steps = cfg.get("steps", 8)
    predictor = Predictor(frames.g, net, checkpoint["stats"], steps, checkpoint["seed"])
    threshold = checkpoint["metrics"]["geometry"]["threshold"]
    key = digest(frames.settings)
    for i, row in enumerate(tqdm(frames.rows, desc="LiDAR ground additions", unit="frame")):
        frame = row["frame"]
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
            frame_ids=ids,
            epoch=checkpoint["epoch"],
            threshold=threshold,
            checkpoint=str(args.checkpoint),
            steps=steps,
            fault_manifest_sha256=fingerprint(
                args.stage2_cache / "partial_loss_faults/val/manifest.json"
            ),
            voxel_size=frames.settings.get("voxel_size"),
        ),
    )


if __name__ == "__main__":
    main()
