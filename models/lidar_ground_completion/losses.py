import torch
import torch.nn.functional as F

from .diffusion import diffuse, ranges


def average(values, mask):
    return values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def huber(delta, beta=0.2):
    return F.huber_loss(delta, torch.zeros_like(delta), reduction="none", delta=beta)


def add_classification_loss(logits, positive, negative, prior, cfg):
    negative_cost = F.softplus(logits)
    if "negative_distance_slopes" in cfg:
        near_slope, far_slope = cfg["negative_distance_slopes"]
        distance = prior.detach()
        multiplier = (
            1.0
            + near_slope * (distance - 10.0).clamp(min=0.0, max=10.0)
            + far_slope * (distance - 20.0).clamp_min(0.0)
        )
        negative_cost = negative_cost * multiplier
    elif "negative_distance_weights" in cfg:
        # Boundaries belong to the farther band. Use the fixed prior, so the
        # model cannot reduce its penalty by predicting a shorter range.
        bands = torch.bucketize(
            prior.detach().contiguous(), prior.new_tensor([10, 20, 40]), right=True
        )
        penalties = negative_cost.new_tensor(cfg["negative_distance_weights"])
        negative_cost = negative_cost * penalties[bands]
    return cfg.get("positive_weight", 0.5) * average(F.softplus(-logits), positive) + cfg.get(
        "negative_weight", 0.5
    ) * average(negative_cost, negative)


def objective(net, b, stats):
    weights = dict(
        add=1.0,
        diffusion=1.0,
        depth=0.5 if net.diffusion else 1.0,
        gradient=0.2,
        elevation=0.5,
        intensity=0.1,
    )
    weights.update(net.cfg.get("weights", {}))
    x = b["features"]
    pred = net(x)
    eligible = b["empty"] if net.fallback else b["supported"]
    pos = eligible & b["add"]
    neg = eligible & (b["non_ground"] | b["no_return"])
    losses = {"add": add_classification_loss(pred["logits"], pos, neg, b["prior"], net.cfg)}
    weight = 1.0
    if net.diffusion:
        pred["residual"], diff, weight = diffuse(net, x, b, stats)
        losses["diffusion"] = average(diff.square(), pos & b["supported"])
    depth = ranges(net, pred, b["prior"], b["supported"])
    error = depth - b["clean"]
    losses["depth"] = average(weight * huber(error), pos)
    losses["elevation"] = average(weight * huber(depth * x[:, 5] - b["height"], 0.1), pos)
    if weights["gradient"]:
        anchors = (
            b["observed"] & b["ground"] & ~b["empty"] & ((b["measured"] - b["clean"]).abs() < 0.15)
        )
        good = pos | anchors
        connected = (
            good[..., 1:]
            & good[..., :-1]
            & (pos[..., 1:] | pos[..., :-1])
            & (b["clean"].diff(dim=-1).abs() < 1.0)
        )
        fixed = torch.where(pos, depth, b["measured"])
        losses["gradient"] = average(weight * huber((fixed - b["clean"]).diff(dim=-1)), connected)
    if "intensity" in pred and weights["intensity"]:
        losses["intensity"] = average(
            huber(pred["intensity"] - b["intensity"].clamp_min(0).log1p()),
            pos & b["has_intensity"][:, None, None],
        )
    losses["total"] = sum(weights[k] * v for k, v in losses.items())
    return losses
