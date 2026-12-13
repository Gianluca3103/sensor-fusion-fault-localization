import json
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from .config import VERSION, Surface, digest, geometry
from .ground_prior import features


class Frames(Dataset):
    def __init__(self, root, split, direct=False, augment=False):
        self.root, self.split = Path(root), split
        self.settings = json.loads((self.root / "settings.json").read_text())
        if self.settings["version"] != VERSION:
            raise ValueError("Cache version mismatch")
        self.g = geometry(self.settings["geometry"])
        self.surface = Surface(**self.settings["surface"])
        self.rows = json.loads((self.root / (split + ".json")).read_text())
        self.identity = digest([self.settings, self.rows])
        self.direct, self.augment = direct, augment
        if augment:
            rays = self.g.ray_directions()
            if not np.allclose(rays[:, ::-1], rays * [1, -1, 1], atol=1e-5):
                raise ValueError("Lateral reflection requires symmetric azimuth calibration")

    def __len__(self):
        return len(self.rows)

    def read(self, i, inputs=True, keys=None):
        row = self.rows[i]
        folder, signature = ("inputs", "source") if inputs else ("targets", "target")
        with np.load(self.root / folder / self.split / row["name"]) as d:
            if str(d["signature"]) != row[signature]:
                raise ValueError("Stale cache: " + row["name"])
            return {k: d[k] for k in (keys or d.files) if k != "signature"}

    def __getitem__(self, i):
        c = self.read(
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
        y = self.read(
            i,
            False,
            [
                "clean",
                "non_ground",
                "no_return",
                "ground",
                "add",
                "xyz",
                "has_intensity",
                "intensity",
            ],
        )
        y.update(
            features=features(c, self.g, self.direct),
            measured=c["range_m"],
            observed=c["ground"],
            prior=c["prior"],
            supported=c["supported"],
            empty=c["empty"],
            height=y.pop("xyz")[..., 2],
        )
        if self.augment and np.random.rand() < 0.5:
            y = {k: v[..., ::-1].copy() if v.ndim >= 2 else v for k, v in y.items()}
            y["features"][4] *= -1
        return y

    def statistics(self):
        if self.split != "train":
            raise ValueError("Training statistics only")
        total = squares = count = 0
        pool = []
        rng = np.random.default_rng(3103)
        for i in range(len(self)):
            c = self.read(i, True, ["prior", "supported"])
            y = self.read(i, False, ["clean", "add"])
            r = (y["clean"] - c["prior"])[y["add"] & c["supported"]].astype(float)
            if len(r):
                count += len(r)
                total += r.sum()
                squares += r @ r
                pool.append(rng.choice(r, 48))
        if not count:
            raise ValueError("No verified training residuals in prior domain")
        mean = float(total / count)
        std = float(np.sqrt(max(squares / count - mean**2, 1.0e-4)))
        samples = rng.choice(np.concatenate(pool), 4096)
        return dict(mean=mean, std=std, pool=((samples - mean) / std).tolist())
