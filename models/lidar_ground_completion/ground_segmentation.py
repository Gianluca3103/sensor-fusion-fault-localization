import numpy as np

from .ground_surface import surface


def segment(points, cfg):
    """IRLS on low spatial quantiles, then refit only surviving ground."""
    xyz = np.asarray(points[:, :3], dtype=np.float64)
    ground = np.zeros(len(xyz), bool)
    quality = np.zeros(len(xyz), np.float32)
    error = np.full(len(xyz), np.nan)
    radius = np.linalg.norm(xyz[:, :2], axis=1)
    usable = (radius > 1.0) & (radius <= cfg.radius) & np.isfinite(xyz).all(1)
    if cfg.forward:
        usable &= xyz[:, 0] >= 0
    p = xyz[usable & (xyz[:, 2] > -4.0) & (xyz[:, 2] < 0.4)]
    if not len(p):
        return ground, quality, error, None
    # Ignore vertical clutter above each tile's lower envelope.
    _, key = np.unique(np.floor(p[:, :2] / 0.65), axis=0, return_inverse=True)
    key = key.ravel()
    low = np.full(key.max() + 1, np.inf)
    np.minimum.at(low, key, p[:, 2])
    seeds = p[p[:, 2] < low[key] + 0.14]
    from .ground_surface import robust

    fit = robust(seeds[(seeds[:, 2] < -0.45) & (seeds[:, 2] > -3.2)][::2], cfg)
    if fit is None or not -3.2 < fit[0][2] < -0.45:
        return ground, quality, error, None
    plane = fit[0]
    seeds = seeds[np.abs(seeds[:, 2] - seeds[:, :2] @ plane[:2] - plane[2]) < 0.65]
    terrain = surface(seeds, cfg)
    for iteration in range(2):
        if terrain is None:
            ground[:] = False
            quality[:] = 0
            error[:] = np.nan
            break
        xy = xyz[usable, :2]
        error[usable] = xyz[usable, 2] - terrain.sample(xy)
        confidence = terrain.confidence(xy)
        quality[usable] = confidence * np.exp(-np.abs(error[usable]) / cfg.tolerance)
        ground[usable] = (np.abs(error[usable]) <= cfg.tolerance) & (confidence >= 0.05)
        if iteration == 0:
            terrain = surface(xyz[ground], cfg)
    return ground, quality, error, terrain
