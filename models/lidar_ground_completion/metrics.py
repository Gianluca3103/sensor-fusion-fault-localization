"""Exact 20 cm voxels, directed point tolerances, paired-ray errors and pooled statistics."""

from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .config import backproject, project_lidar
from .merge import fuse, proposal
from .voxel import centroids

CUTS = np.r_[np.linspace(0, 1, 41), 1.000001]


def voxels(xyz):
    q = np.floor(xyz[:, :3].astype(float) / 0.2).astype(np.int64)
    return np.ascontiguousarray(q).view(np.dtype("V24")).ravel()


def sweep(c, y, g, pred, fallback, size=None):
    points, scores, _ = proposal(c, g, *pred[:2], 0, fallback=fallback)
    truth = np.unique(voxels(y["xyz"][y["add"]]))
    if size is not None and not np.all(np.asarray(size) == 0.2):
        # A centroid may cross a scoring boundary when the grids differ.
        rows = []
        for cut in CUTS:
            keys = np.unique(voxels(centroids(points[scores >= cut], size)))
            rows.append((np.isin(keys, truth).sum(), len(keys), len(truth)))
        return np.asarray(rows)
    order = np.argsort(-scores)
    keys, first = np.unique(voxels(points[order]), return_index=True)
    scores = scores[order[first]]
    correct = np.isin(keys, truth)

    def counts(values):
        return len(values) - np.searchsorted(np.sort(values), CUTS)

    return np.stack((counts(scores[correct]), counts(scores), np.full(len(CUTS), len(truth))), 1)


def ratio(num, denom):
    return float(num / max(denom, 1))


def classification(tp, n, truth):
    return dict(
        iou=ratio(tp, n + truth - tp),
        precision=ratio(tp, n),
        recall=ratio(tp, truth),
        f1=ratio(2 * tp, n + truth),
    )


def select(counts):
    curve = [
        dict(threshold=float(cut), **classification(*row))
        for cut, row in zip(CUTS, counts, strict=False)
    ]
    return max(curve, key=lambda x: (x["iou"], x["threshold"])), curve


def nearest(x, y):
    if not len(y):
        return np.full(len(x), np.inf)
    return cKDTree(y).query(x)[0]


def counts(c, y, g, depth, mask, region, size=None):
    chosen, target = mask & region, y["add"] & region
    pred = backproject(*np.nonzero(chosen), depth[chosen], g)
    pred = centroids(pred, size)
    truth = y["xyz"][target]
    p, t = np.unique(voxels(pred)), np.unique(voxels(truth))
    forward, reverse = nearest(pred, truth), nearest(truth, pred)
    paired = chosen & target
    err = depth[paired] - y["clean"][paired]
    height = depth[paired] * g.ray_directions()[..., 2][paired] - y["xyz"][..., 2][paired]
    edges = paired[:, 1:] & paired[:, :-1] & (np.abs(np.diff(y["clean"])) < 1)
    grad = np.diff(depth - y["clean"])[edges]
    domain = target & c["supported"]
    close = paired & (np.abs(depth - y["clean"]) <= 0.2)
    result = Counter(
        tp=len(np.intersect1d(p, t)),
        pv=len(p),
        tv=len(t),
        generated=len(pred),
        accepted_rays=int(chosen.sum()),
        missing=len(truth),
        paired=len(err),
        edges=len(grad),
        eligible=int(domain.sum()),
        recovered=int(close.sum()),
        recovered_supported=int((domain & close).sum()),
        gradient=float(np.abs(grad).sum()),
        non_ground=int((chosen & y["non_ground"]).sum()),
        no_return=int((chosen & y["no_return"]).sum()),
        uncertain=int((chosen & y["unknown"]).sum()),
        behind=int((chosen & ~y["no_return"] & (depth > y["clean"] + 0.05)).sum()),
    )
    for tol in (0.1, 0.2, 0.5):
        result[f"p{tol}"] = int((forward <= tol).sum())
        result[f"r{tol}"] = int((reverse <= tol).sum())
    if len(pred) and len(truth):
        result.update(
            dict(fd=float(forward.sum()), rd=float(reverse.sum()), nf=len(pred), nr=len(truth))
        )
    for k, v in (("range", err), ("elevation", height)):
        result[k + "1"] = float(np.abs(v).sum())
        result[k + "2"] = float((v**2).sum())
    return result


def summarize(v):
    out = classification(v["tp"], v["pv"], v["tv"])
    out.update(
        {
            k: v[k]
            for k in (
                "generated",
                "accepted_rays",
                "missing",
                "non_ground",
                "no_return",
                "behind",
                "uncertain",
                "paired",
                "duplicates",
                "eligible",
            )
        }
    )
    out.update(
        prior_coverage=ratio(v["eligible"], v["missing"]),
        eligible_recall=ratio(v["recovered_supported"], v["eligible"]),
        all_ray_recall=ratio(v["recovered"], v["missing"]),
        preservation=ratio(v["preserved"], v["original"]) if v["original"] else None,
        gradient_mae=ratio(v["gradient"], v["edges"]) if v["edges"] else None,
        chamfer=0.5 * (v["fd"] / v["nf"] + v["rd"] / v["nr"]) if v["nf"] else None,
    )
    for k in ("range", "elevation"):
        out[k + "_mae"] = v[k + "1"] / v["paired"] if v["paired"] else None
        out[k + "_rmse"] = (v[k + "2"] / v["paired"]) ** 0.5 if v["paired"] else None
    for tol in (0.1, 0.2, 0.5):
        p = ratio(v[f"p{tol}"], v["generated"])
        r = ratio(v[f"r{tol}"], v["missing"])
        out.update(
            {
                f"precision_{tol}": p,
                f"recall_{tol}": r,
                f"f1_{tol}": 2 * p * r / max(p + r, 1.0e-12),
            }
        )
    return out


class Report:
    def __init__(self, size=None):
        self.size = size
        self.groups = defaultdict(list)

    def add(self, meta, c, y, g, pred, threshold, fallback):
        depth, scores, intensity = pred
        xyz, probs, mask = proposal(c, g, depth, scores, threshold, intensity, fallback)
        original = c["points"]
        result, provenance, info = fuse(
            original,
            xyz,
            xyz[:0],
            g,
            probs,
            forward=False,
            voxel_size=self.size,
            populations=(c.get("population"), None, None),
            details=True,
        )
        preserved = (
            int(np.count_nonzero(info["source_flags"] & 1))
            if self.size is not None
            else int((result[: len(original), : original.shape[1]] == original).all(1).sum())
        )
        if self.size is None:
            duplicates = len(xyz) - int((provenance == 1).sum())
        else:
            collisions = project_lidar(result, g).collision_count
            initial = project_lidar(original, g).collision_count
            duplicates = int(np.maximum(collisions - np.maximum(initial, 1), 0).sum())
        audit = dict(
            original=len(original),
            duplicates=duplicates,
            preserved=preserved,
        )
        size = int(y["add"].sum())
        groups = [
            "overall",
            "fault/" + meta["fault"],
            "severity/" + str(meta["severity"]),
            "missing/"
            + (
                "0"
                if not size
                else "1-999"
                if size < 1000
                else "1000-4999"
                if size < 5000
                else "5000+"
            ),
        ]
        for label, region in (
            ("all", c["empty"]),
            ("candidate", c["empty"] if fallback else c["supported"]),
        ):
            v = counts(c, y, g, depth, mask, region, self.size)
            v.update(audit)
            for name in groups:
                self.groups[label + "/" + name].append(v)
            for tag, values, bounds in (
                ("confidence", c["confidence"], [0, 0.1, 0.3, 0.6, 1.01]),
                ("range", np.where(y["add"], y["clean"], depth), [0, 10, 20, 40, np.inf]),
            ):
                for lo, hi in zip(bounds, bounds[1:], strict=False):
                    area = region & (values >= lo) & (values < hi)
                    if ((mask | y["add"]) & area).any():
                        self.groups[f"{label}/{tag}/{lo}-{hi}"].append(
                            counts(c, y, g, depth, mask, area, self.size)
                        )

    def finish(self):
        results = {}
        for group, rows in self.groups.items():
            pooled = Counter()
            for row in rows:
                pooled.update(row)
            values = [summarize(row) for row in rows]
            macro = {}
            for key in values[0]:
                valid = [v[key] for v in values if v[key] is not None]
                macro[key] = float(np.mean(valid)) if valid else None
            results[group] = dict(frames=len(rows), pooled=summarize(pooled), macro=macro)
        return results
