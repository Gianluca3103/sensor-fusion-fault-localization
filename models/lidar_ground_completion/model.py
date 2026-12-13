"""Shared-weight range U-Net. ADD always runs on a separate, static pass."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class Conv(nn.Module):
    def __init__(self, a, b, circular, dilation=1, stride=1):
        super().__init__()
        self.d = dilation
        self.circular = circular
        self.conv = nn.Conv2d(a, b, 3, padding=(1, 0), dilation=(1, dilation), stride=(1, stride))

    def forward(self, x):
        if self.circular:
            cols = torch.arange(-self.d, x.size(3) + self.d, device=x.device) % x.size(3)
            x = x.index_select(3, cols)
        else:
            x = F.pad(x, (self.d, self.d))
        return self.conv(x)


class Block(nn.Module):
    def __init__(self, a, b, circular, dropout, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, a),
            nn.SiLU(),
            Conv(a, b, circular, dilation),
            nn.GroupNorm(8, b),
            nn.SiLU(),
            nn.Dropout2d(dropout),
            Conv(b, b, circular, dilation),
        )
        self.skip = nn.Identity() if a == b else nn.Conv2d(a, b, 1)

    def forward(self, x):
        return self.net(x) + self.skip(x)


class GroundNet(nn.Module):
    def __init__(self, g, cfg):
        super().__init__()
        self.cfg = cfg
        distance_weights = cfg.get("negative_distance_weights")
        if "negative_distance_weights" in cfg and (
            not isinstance(distance_weights, (list, tuple))
            or len(distance_weights) != 4
            or any(
                not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0
                for weight in distance_weights
            )
        ):
            raise ValueError("negative_distance_weights needs four finite, positive values")
        if "negative_distance_slopes" in cfg:
            slopes = cfg["negative_distance_slopes"]
            if "negative_distance_weights" in cfg:
                raise ValueError(
                    "Specify either distance bin weights or a continuous distance ramp"
                )
            if (
                not isinstance(slopes, (list, tuple))
                or len(slopes) != 2
                or any(
                    not isinstance(slope, (int, float)) or not math.isfinite(slope) or slope < 0
                    for slope in slopes
                )
            ):
                raise ValueError("negative_distance_slopes needs two finite, nonnegative slopes")
        self.diffusion = cfg["kind"] in ("x0", "epsilon")
        self.direct = cfg["kind"] == "direct"
        self.fallback = self.direct or cfg.get("fallback", False)
        base = cfg.get("width", 32)
        circ = math.isclose(g.azimuth_span_rad, math.tau, abs_tol=1e-8)
        drop = cfg.get("dropout", 0.1)
        widths = [base * 2**i for i in range(4)]
        self.stem = Conv(11, base, circ)
        if self.diffusion:
            self.noisy = Conv(1 + int(cfg.get("self_condition", False)), base, circ)
            self.time = nn.Sequential(
                nn.Linear(base, 4 * base), nn.SiLU(), nn.Linear(4 * base, base)
            )
            self.register_buffer("freq", torch.exp(torch.linspace(0, -math.log(10000), base // 2)))
        self.enc = nn.ModuleList(Block(w, w, circ, drop) for w in widths)
        self.down = nn.ModuleList(Conv(w, 2 * w, circ, stride=2) for w in widths[:-1])
        self.deep = nn.Sequential(
            *(Block(widths[-1], widths[-1], circ, drop, d) for d in (2, 8, 24))
        )
        self.up = nn.ModuleList(Block(3 * w, w, circ, drop) for w in reversed(widths[:-1]))
        self.add = nn.Conv2d(base, 1, 1)
        self.depth = nn.Conv2d(base, 1, 1)
        self.intensity = nn.Conv2d(base, 1, 1) if cfg.get("intensity", True) else None
        self.absolute = nn.Conv2d(base, 1, 1) if self.fallback and not self.direct else None
        self.low, self.high = g.min_range_m, g.max_range_m

    def trunk(self, x):
        skips = []
        for block, down in zip(self.enc, self.down, strict=False):
            skips.append(block(x))
            x = down(skips[-1])
        x = self.deep(self.enc[-1](x))
        for up, skip in zip(self.up, reversed(skips), strict=False):
            x = up(torch.cat((F.interpolate(x, size=skip.shape[-2:], mode="nearest"), skip), 1))
        return x

    def forward(self, features):
        x = self.trunk(self.stem(features))
        prediction = {"logits": self.add(x)[:, 0].float()}
        if self.intensity is not None:
            prediction["intensity"] = self.intensity(x)[:, 0].float()
        if self.fallback:
            head = self.depth if self.direct else self.absolute
            prediction["absolute"] = (
                self.low + (self.high - self.low) * head(x)[:, 0].float().sigmoid()
            )
        if not self.diffusion and not self.direct:
            prediction["residual"] = self.depth(x)[:, 0].float()
        return prediction

    def denoise(self, features, state, time, previous=None):
        angle = time[:, None] * self.freq[None]
        emb = self.time(torch.cat((angle.sin(), angle.cos()), 1))
        noisy = state[:, None]
        if self.cfg.get("self_condition", False):
            noisy = torch.stack(
                (state, torch.zeros_like(state) if previous is None else previous), 1
            )
        x = self.stem(features) + self.noisy(noisy) + emb[:, :, None, None]
        return self.depth(self.trunk(x))[:, 0].float()
