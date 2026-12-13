"""Thresholds are selected on validation and bound to the exact inference settings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .cache import fingerprint, save_json
from .config import Surface, digest, geometry
from .data import Frames
from .diffusion import ddim, ranges
from .ground_prior import condition, features
from .merge import fuse, proposal
from .metrics import Report, select, sweep
from .model import GroundNet
from .voxel import reduce_cloud


class Predictor:
    def __init__(self, g, net=None, stats=None, steps=8, seed=3103):
        self.g, self.net, self.stats = g, net, stats
        self.steps, self.seed = steps, seed
        self.fallback = bool(net and net.fallback)

    @torch.inference_mode()
    def __call__(self, c, index=0):
        if self.net is None:
            return c["prior"], c["confidence"], None
        net = self.net.eval()
        device = next(net.parameters()).device
        x = torch.from_numpy(features(c, self.g, net.direct)[None]).to(device)
        pred = net(x)
        if net.diffusion:
            pred["residual"] = ddim(net, x, self.stats, self.steps, self.seed + index)
        depth = ranges(
            net,
            pred,
            torch.as_tensor(c["prior"], device=device),
            torch.as_tensor(c["supported"], device=device),
        )
        intensity = pred.get("intensity")
        if intensity is not None:
            intensity = intensity[0].clamp(0, 10).expm1().cpu().numpy()
        return depth[0].cpu().numpy(), pred["logits"][0].sigmoid().cpu().numpy(), intensity


def load(path, settings, steps, device, val=None):
    g = geometry(settings["geometry"])
    if path is None:
        return Predictor(g)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["settings"] != settings or (val and val != payload["validation"]):
        raise ValueError("Incompatible checkpoint or validation split")
    net = GroundNet(g, payload["config"]).to(device)
    net.load_state_dict(payload["model"])
    return Predictor(g, net, payload["stats"], steps, payload["seed"])


def calibrate(frames, predictor):
    if frames.split != "val":
        raise ValueError("Threshold calibration requires validation")
    total = 0
    for i in tqdm(range(len(frames)), desc="Validation geometry"):
        c = frames.read(
            i,
            True,
            [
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
        pred = predictor(c, i)
        y = frames.read(i, False, ["xyz", "add"])
        total = total + sweep(
            c, y, frames.g, pred, predictor.fallback, frames.settings.get("voxel_size")
        )
    return select(total)


def arguments(parser):
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Omit for geometric baseline")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[8])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def signature(settings, checkpoint, steps):
    return digest([settings, fingerprint(checkpoint) if checkpoint else "geometric", steps])


def run(args, step):
    frames = Frames(args.cache, args.split)
    predictor = load(
        args.checkpoint,
        frames.settings,
        step,
        args.device,
        frames.identity if args.split == "val" else None,
    )
    root = args.output / f"steps_{step}"
    path = root / "calibration.json"
    key = signature(frames.settings, args.checkpoint, step)
    if args.split == "val":
        best, curve = calibrate(frames, predictor)
        save_json(path, dict(key=key, validation=frames.identity, best=best, curve=curve))
    else:
        saved = json.loads(path.read_text())
        if key != saved["key"] or saved["validation"] != Frames(args.cache, "val").identity:
            raise ValueError("Use frozen validation calibration for this checkpoint and sampler")
        best = saved["best"]
    report = Report(frames.settings.get("voxel_size"))
    for i, row in enumerate(tqdm(frames.rows, desc=args.split)):
        c = frames.read(i)
        pred = predictor(c, i)
        report.add(
            row, c, frames.read(i, False), frames.g, pred, best["threshold"], predictor.fallback
        )
    results = report.finish()
    save_json(
        root / (args.split + ".json"),
        dict(threshold=best["threshold"], key=key, split=frames.identity, metrics=results),
    )
    print(step, best["threshold"], results["all/overall"]["pooled"], root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    for step in args.steps:
        run(args, step)


def export():
    p = argparse.ArgumentParser(description="Run without targets, labels or dataset access")
    p.add_argument("--settings", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--fault-map", type=Path)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--steps", type=int, default=8)
    args = p.parse_args()
    settings = json.loads(args.settings.read_text())
    saved = json.loads(args.calibration.read_text())
    if signature(settings, args.checkpoint, args.steps) != saved["key"]:
        p.error("Wrong calibration")
    if bool(args.fault_map) != settings["independent_fault"]:
        p.error("Independent fault channel must match the cache settings")
    model = load(
        args.checkpoint, settings, args.steps, "cuda" if torch.cuda.is_available() else "cpu"
    )
    points = np.load(args.input, allow_pickle=False)
    size = settings.get("voxel_size")
    points, population, _, _ = reduce_cloud(points, size)
    cfg = Surface(**settings["surface"])
    c = condition(points, model.g, cfg, np.load(args.fault_map) if args.fault_map else None)
    depth, prob, intensity = model(c)
    xyz, scores, _ = proposal(
        c, model.g, depth, prob, saved["best"]["threshold"], intensity, model.fallback
    )
    xyz, counts, scores, _ = reduce_cloud(xyz, size, scores=scores)
    out, source, extra = fuse(
        points,
        xyz,
        xyz[:0],
        model.g,
        scores,
        forward=cfg.forward,
        voxel_size=size,
        populations=(population, counts, None),
        details=True,
    )
    if size is not None:
        extra["ground_population"] = counts
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        args.output, points=out, provenance=source, ground=xyz, scores=scores, **extra
    )
