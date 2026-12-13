"""Offline point layers and matching PNG range panels."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import project_lidar
from .data import Frames
from .evaluate import load, signature
from .merge import fuse, proposal
from .metrics import voxels
from .voxel import centroids, reduce_cloud


def render(frames, index, models, root, objects=None):
    g = frames.g
    c = frames.read(index)
    y = frames.read(index, False)
    original = c["points"]
    size = frames.settings.get("voxel_size")
    layers = []
    panels = []
    colors = dict(
        direct="#faac57", residual="#ac95ff", x0="#f384ce", epsilon="#78aaff", geometric="#f4cf47"
    )
    colors["distance-weighted residual"] = "#ff9d67"
    width = max(g.azimuth_bins, 520)
    height = max(80, g.shape[0])

    def layer(label, xyz, color, visible=False, heat=None):
        xyz = np.asarray(xyz[:, :3], dtype="<f4")
        rgb = np.array(list(bytes.fromhex(color[1:])))
        pixels = np.zeros((*g.shape, 3), np.uint8)
        p = project_lidar(xyz, g)
        value = p.range_m if heat is None else heat
        brightness = np.clip(value / 40 if heat is None else value, 0, 1)
        pixels[p.valid] = rgb * (0.23 + 0.77 * brightness[p.valid, None])
        panel = Image.new("RGB", (width, height + 26), "#101c28")
        panel.paste(
            Image.fromarray(pixels).resize((width, height), Image.Resampling.NEAREST), (0, 26)
        )
        ImageDraw.Draw(panel).text((8, 5), f"{label}    {len(xyz):,}", fill=color)
        panels.append(panel)
        layers.append(
            dict(
                label=label,
                color=color,
                visible=visible,
                xyz=base64.b64encode(xyz.tobytes()).decode(),
            )
        )

    layer("Clean LiDAR", y.get("clean_points", y["xyz"][~y["no_return"]]), "#5ad5fa")
    layer("Faulty LiDAR", original, "#64e49a", True)
    layer("Surviving ground", original[c["point_ground"]], "#13bea2")
    layer("Ground prior", centroids(c["prior_xyz"], size), "#f4cf47")
    for lo, hi, color in [(0, 0.25, "#7d6a52"), (0.25, 0.55, "#d59243"), (0.55, 1.01, "#ffeb79")]:
        region = c["supported"] & (c["confidence"] >= lo) & (c["confidence"] < hi)
        xyz = g.ray_directions()[region] * c["prior"][region, None]
        layer(f"Prior confidence {lo:.2f} to {min(hi, 1):.2f}", xyz, color, heat=c["confidence"])
    truth = y["xyz"][y["add"]]
    layer("Missing ground reference", truth, "#edf7ff")
    for n, (name, model, threshold) in enumerate(models):
        if name == "residual" and "negative_distance_weights" in model.net.cfg:
            name = "distance-weighted residual"
        depth, prob, intensity = model(c, index)
        points, scores, _ = proposal(c, g, depth, prob, threshold, intensity, model.fallback)
        points, weights, scores, _ = reduce_cloud(points, size, scores=scores)
        layer(f"{name} additions @ {threshold:.3f}", points, colors[name], n == len(models) - 1)
        px, tx = voxels(points), voxels(truth)
        layer(name + " false positives", points[~np.isin(px, tx)], "#ff596b")
        layer(name + " unreconstructed", truth[~np.isin(tx, px)], "#47aaff")
        extra = points[:0] if objects is None else objects["objects"]
        merged, src, info = fuse(
            original,
            points,
            extra,
            g,
            scores,
            None if objects is None else objects.get("scores"),
            forward=frames.surface.forward,
            voxel_size=size,
            details=True,
            populations=(
                c.get("population"),
                weights,
                None if objects is None else objects.get("object_population"),
            ),
        )
        if objects is not None:
            used = src == 2 if size is None else (info["source_flags"] & 4) != 0
            layer(name + " accepted objects", merged[used], "#e5884b")
        layer(name + " merged scan", merged, "#abc9db")
    root.parent.mkdir(parents=True, exist_ok=True)
    png = Image.new("RGB", (width, len(panels) * (height + 26)))
    for i, panel in enumerate(panels):
        png.paste(panel, (0, i * (height + 26)))
    png.save(root.with_suffix(".png"))
    page = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    page = page.replace("__DATA__", json.dumps(layers)).replace(
        "__FRAME__", frames.rows[index]["frame"]
    )
    if frames.settings["mode"].startswith("estimated"):
        page = page.replace(
            "<h1>Ground returns</h1>",
            "<h1>Ground returns</h1><small>Estimated beams · unverified</small>",
        )
    root.with_suffix(".html").write_text(page, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--pair",
        nargs=2,
        action="append",
        required=True,
        metavar=("CHECKPOINT_OR_prior", "CALIBRATION"),
    )
    p.add_argument("--indices", type=int, nargs="+", default=[0])
    p.add_argument("--objects", type=Path, help="Directory of per-sample object NPZs")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    frames = Frames(args.cache, args.split)
    models = []
    for path, filename in args.pair:
        ckpt = None if path == "prior" else Path(path)
        cal = Path(filename)
        saved = json.loads(cal.read_text())
        steps = int(cal.parent.name.split("_")[-1])
        if signature(frames.settings, ckpt, steps) != saved["key"]:
            p.error("Calibration does not match model")
        pred = load(ckpt, frames.settings, steps, args.device)
        models.append(
            (pred.net.cfg["kind"] if pred.net else "geometric", pred, saved["best"]["threshold"])
        )
    for i in args.indices:
        objects = None
        if args.objects:
            with np.load(args.objects / frames.rows[i]["name"]) as data:
                objects = dict(data)
        render(frames, i, models, args.output / Path(frames.rows[i]["name"]).stem, objects)
