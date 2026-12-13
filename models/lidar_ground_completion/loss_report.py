"""Display logged train and validation loss components."""

import argparse
import json
from collections import deque
from pathlib import Path

COMPONENTS = (
    ("diffusion", "diffusion_mse"),
    ("add", "add_bce"),
    ("depth", "range_huber"),
    ("elevation", "elevation_huber"),
    ("gradient", "scanline_huber"),
    ("intensity", "intensity_huber"),
)


def format_epoch(record):
    geometry = record["geometry"]
    lines = [
        f"Epoch {record['epoch']:03d} | train {record['train']['total']:.5f} "
        f"val {record['val']['total']:.5f} | missing ground IoU {geometry['iou']:.2%} "
        f"F1 {geometry['f1']:.2%} @ {geometry['threshold']:.4f}"
    ]
    for split in ("train", "val"):
        loss = record[split]
        terms = " ".join(f"{label}={loss[key]:.5f}" for key, label in COMPONENTS if key in loss)
        lines.append(f"  {split.capitalize():5} | {terms}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path, help="Path to history.jsonl")
    parser.add_argument("--last", type=int, default=5)
    args = parser.parse_args()
    if args.last < 1:
        parser.error("--last must be positive")
    with args.history.open(encoding="utf-8") as file:
        # A concurrent trainer may be in the middle of appending the final row.
        rows = deque(
            (line for line in file if line.endswith("\n") and line.strip()), maxlen=args.last
        )
    for line in rows:
        print(format_epoch(json.loads(line)))


if __name__ == "__main__":
    main()
