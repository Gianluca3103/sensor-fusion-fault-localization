"""Train an independent ground model, retaining actual validation geometry winners."""

import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .cache import atomic, save_json
from .data import Frames
from .evaluate import Predictor, calibrate
from .loss_report import format_epoch
from .losses import objective
from .model import GroundNet


def event_writer(path):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ModuleNotFoundError as error:
        if error.name != "tensorboard":
            raise
        print("TensorBoard is unavailable. Metrics will be saved to history.jsonl.", flush=True)
        return nullcontext()
    return SummaryWriter(str(path))


def epoch(net, loader, stats, device, amp, scaler, number, optimizer=None):
    training = optimizer is not None
    scaled_training = training and scaler.is_enabled()
    net.train(training)
    totals = {}
    skipped_batches = 0
    for batch in tqdm(loader, desc=f"{'train' if training else 'val'} {number:03d}"):
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=amp):
            terms = objective(net, b, stats)
        if not torch.isfinite(terms["total"]):
            raise FloatingPointError("Nonfinite ground objective")
        if training:
            scaler.scale(terms["total"]).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=not scaled_training
            )
            # unscale_ records overflows before clipping. update() uses those
            # records to back off the loss scale even when we skip the step.
            if scaled_training and not torch.isfinite(grad_norm):
                skipped_batches += 1
            else:
                scaler.step(optimizer)
            scaler.update()
        for k, v in terms.items():
            totals[k] = totals.get(k, 0.0) + float(v.detach()) / len(loader)
    if scaled_training:
        if skipped_batches == len(loader):
            raise FloatingPointError(
                "AMP skipped every optimizer step. Try training without --amp."
            )
        if skipped_batches:
            print(
                f"Epoch {number:03d} | AMP skipped {skipped_batches}/{len(loader)} batches "
                f"with non-finite gradients | loss scale={scaler.get_scale():g}",
                flush=True,
            )
        totals["amp_skipped_batches"] = skipped_batches
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "cache", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=3103)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--augment", action="store_true")
    start_mode = p.add_mutually_exclusive_group()
    start_mode.add_argument("--resume", action="store_true")
    start_mode.add_argument(
        "--init-from", type=Path, help="Start a new run with weights from a compatible checkpoint"
    )
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg["kind"] not in ("direct", "residual", "x0", "epsilon"):
        p.error("Train a neural configuration")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    last = root / "last.ckpt"
    if last.exists() and not args.resume:
        p.error("Use --resume or supply a fresh output directory")
    train = Frames(args.cache, "train", cfg["kind"] == "direct", args.augment)
    val = Frames(args.cache, "val", cfg["kind"] == "direct")

    def loader(dataset, shuffle):
        return DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.workers,
            pin_memory=args.device.startswith("cuda"),
        )

    train_loader, val_loader = loader(train, True), loader(val, False)
    device = torch.device(args.device)
    net = GroundNet(train.g, cfg).to(device)
    print(
        f"{cfg['kind']} | {sum(p.numel() for p in net.parameters()):,} parameters | "
        f"{train.g.shape} | {len(train)} train / {len(val)} val | {train.settings['mode']}"
    )
    if net.diffusion:
        print(
            f"Diffusion training samples one timestep from {cfg.get('timesteps', 100)}. "
            f"Validation uses {cfg.get('steps', 8)} DDIM steps.",
            flush=True,
        )
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.get("lr", 2e-4), weight_decay=0.005)
    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=cfg.get("amp_init_scale", 65536.0),
        enabled=args.amp and device.type == "cuda",
    )
    identity = dict(
        training=train.identity,
        validation=val.identity,
        settings=train.settings,
        config=cfg,
        seed=args.seed,
        augment=args.augment,
        batch=args.batch_size,
        amp=args.amp,
    )
    start, stale, scores = 1, 0, dict(iou=-1.0, f1=-1.0)
    warm_start = None
    if args.resume:
        data = torch.load(last, map_location="cpu", weights_only=True)
        if any(data[k] != v for k, v in identity.items()):
            raise ValueError("Changed cache or configuration")
        start, stale, scores = data["epoch"] + 1, data["stale"], data["scores"]
        net.load_state_dict(data["model"])
        optimizer.load_state_dict(data["optimizer"])
        scaler.load_state_dict(data["scaler"])
        stats = data["stats"]
        warm_start = data.get("warm_start")
    elif args.init_from:
        source = torch.load(args.init_from, map_location="cpu", weights_only=True)
        for key in ("training", "validation", "settings"):
            if source[key] != identity[key]:
                raise ValueError(f"Initialization checkpoint has a different {key} cache")
        allowed_changes = {
            "intensity",
            "weights",
            "amp_init_scale",
            "negative_distance_weights",
            "negative_distance_slopes",
        }
        source_cfg = {k: v for k, v in source["config"].items() if k not in allowed_changes}
        target_cfg = {k: v for k, v in cfg.items() if k not in allowed_changes}
        if source_cfg != target_cfg:
            raise ValueError("Initialization checkpoint has a different model configuration")
        model_state = source["model"]
        if net.intensity is None:
            model_state = {k: v for k, v in model_state.items() if not k.startswith("intensity.")}
        net.load_state_dict(model_state)
        stats = source["stats"]
        warm_start = dict(checkpoint=str(args.init_from), epoch=source["epoch"])
        print(f"Initialized from epoch {source['epoch']} of {args.init_from}", flush=True)
    else:
        stats = train.statistics() if net.diffusion else {}
    run_metadata = {**identity, "warm_start": warm_start} if warm_start else identity
    save_json(root / "run.json", run_metadata)
    with event_writer(root / "events") as writer:
        for i in range(start, args.epochs + 1):
            torch.manual_seed(args.seed + i)
            np.random.seed(args.seed + i)
            a = epoch(net, train_loader, stats, device, args.amp, scaler, i, optimizer)
            b = epoch(net, val_loader, stats, device, args.amp, scaler, i)
            pred = Predictor(val.g, net, stats, cfg.get("steps", 8), args.seed)
            best, curve = calibrate(val, pred)
            record = dict(epoch=i, train=a, val=b, geometry=best)
            print(format_epoch(record), flush=True)
            if writer is not None:
                for name in ("train", "val", "geometry"):
                    for k, v in record[name].items():
                        writer.add_scalar(f"{name}/{k}", v, i)
            with (root / "history.jsonl").open("a") as f:
                print(json.dumps(record), file=f)
            improved = [k for k in scores if best[k] > scores[k]]
            scores.update({k: best[k] for k in improved})
            stale = 0 if improved else stale + 1
            payload = dict(
                **run_metadata,
                model=net.state_dict(),
                stats=stats,
                scores=scores,
                epoch=i,
                stale=stale,
                metrics=record,
                curve=curve,
            )
            for k in improved:
                atomic(
                    root / f"best_ground_{k}.ckpt", lambda f, state=payload: torch.save(state, f)
                )
            atomic(
                last,
                lambda f, state=payload: torch.save(
                    dict(**state, optimizer=optimizer.state_dict(), scaler=scaler.state_dict()), f
                ),
            )
            if improved:
                from .visualization import render

                render(val, 0, [(cfg["kind"], pred, best["threshold"])], root / f"epoch_{i:03d}")
            if stale >= args.patience:
                break
