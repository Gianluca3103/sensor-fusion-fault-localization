"""Cosine schedule, masked residual target, deterministic DDIM (eta=0)."""

import math

import torch


def schedule(steps, device):
    t = torch.linspace(0, 1, steps + 1, device=device, dtype=torch.float64)
    alpha = torch.cos((t + 0.008) / 1.008 * math.pi / 2).square()
    return torch.cumprod((alpha[1:] / alpha[:-1]).clamp(0.001, 1), 0).float()


def clean_state(state, pred, a, kind):
    if kind == "x0":
        return pred
    return (state - (1 - a).sqrt() * pred) / a.sqrt()


def diffuse(net, x, batch, stats):
    """Sample nuisance values independently from the marginal training residual pool."""
    n = net.cfg.get("timesteps", 100)
    t = torch.randint(n, (len(x),), device=x.device)
    a = schedule(n, x.device)[t, None, None]
    valid = batch["add"] & batch["supported"]
    residual = (batch["clean"] - batch["prior"] - stats["mean"]) / stats["std"]
    pool = torch.as_tensor(stats["pool"], dtype=x.dtype, device=x.device)
    other = pool[torch.randint(len(pool), residual.shape, device=x.device)]
    x0 = torch.where(valid, residual, other)
    noise = torch.randn_like(x0)
    state = a.sqrt() * x0 + (1 - a).sqrt() * noise
    previous = None
    kind = net.cfg["kind"]
    if net.cfg.get("self_condition", False) and torch.rand(()) < 0.5:
        with torch.no_grad():
            previous = clean_state(state, net.denoise(x, state, t), a, kind).clamp(-8, 8)
    raw = net.denoise(x, state, t, previous)
    estimate = clean_state(state, raw, a, kind)
    weight = torch.ones_like(a) if kind == "x0" else a.sqrt()
    return (estimate * stats["std"] + stats["mean"], raw - (x0 if kind == "x0" else noise), weight)


@torch.no_grad()
def ddim(net, x, stats, steps, seed):
    n = net.cfg.get("timesteps", 100)
    if not 1 <= steps <= n:
        raise ValueError("Invalid DDIM step count")
    bars = schedule(n, x.device)
    times = torch.linspace(n - 1, 0, steps).round().long().tolist()
    gen = torch.Generator(device=x.device).manual_seed(seed)
    state = torch.randn((len(x), *x.shape[-2:]), device=x.device, generator=gen)
    previous = None
    for i, t in enumerate(times):
        a = bars[t]
        raw = net.denoise(x, state, torch.full((len(x),), t, device=x.device), previous)
        previous = clean_state(state, raw, a, net.cfg["kind"]).clamp(-8, 8)
        eps = (state - a.sqrt() * previous) / (1 - a).sqrt()
        if i + 1 < len(times):
            b = bars[times[i + 1]]
            state = b.sqrt() * previous + (1 - b).sqrt() * eps
    return previous * stats["std"] + stats["mean"]


def ranges(net, pred, prior, supported):
    if net.direct:
        return pred["absolute"]
    depth = prior + pred["residual"]
    return torch.where(supported, depth, pred["absolute"]) if net.fallback else depth
