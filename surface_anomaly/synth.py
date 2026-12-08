"""
Synthetic 64x64 grey surfaces (metal, fabric, concrete) with optional defects (scratch, stain, hole, patch).

Everything is generated from a seeded random generator, so no dataset has to be downloaded and every number in the
README can be reproduced. Each defective image comes with its exact mask (the pixels that are really damaged),
which lets us measure not only "is the part bad?" but also "did the model point at the right place?".
"""

import numpy as np
from scipy.ndimage import gaussian_filter

SIZE = 64
TEXTURES = ["metal", "fabric", "concrete"]
DEFECTS = ["scratch", "stain", "hole", "patch"]


def _noise(rng, sigma):
    """Smooth random field with zero mean and unit spread; `sigma` can differ per axis (streaks)."""
    field = gaussian_filter(rng.standard_normal((SIZE, SIZE)), sigma, mode="wrap")
    return (field - field.mean()) / (field.std() + 1e-9)


def normal(texture: str, rng: np.random.Generator) -> np.ndarray:
    """One good surface, values in [0, 1]."""
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    if texture == "metal":    # brushed metal: long horizontal streaks
        img = 0.55 + 0.07 * _noise(rng, (0.6, 10.0)) + 0.02 * _noise(rng, 1.0)
    elif texture == "fabric":  # woven cloth: regular grid with a random phase
        px, py = rng.uniform(0, 2 * np.pi, 2)
        img = 0.5 + 0.12 * np.sin(2 * np.pi * x / 6 + px) * np.sin(2 * np.pi * y / 6 + py) + 0.03 * _noise(rng, 1.0)
    elif texture == "concrete":  # blotchy and rough
        img = 0.5 + 0.09 * _noise(rng, 4.0) + 0.04 * _noise(rng, 0.8)
    else:
        raise ValueError(f"unknown texture: {texture}")
    return np.clip(img, 0, 1).astype(np.float32)


def _scratch(img, rng):
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    length, angle = rng.uniform(14, 40), rng.uniform(0, np.pi)
    cx, cy = rng.uniform(16, SIZE - 16, 2)
    dx, dy = np.cos(angle), np.sin(angle)
    t = np.clip((x - cx) * dx + (y - cy) * dy, -length / 2, length / 2)   # closest point on the segment
    dist = np.hypot(x - (cx + t * dx), y - (cy + t * dy))
    weight = np.clip(1.6 - dist, 0, 1)                                    # about 2 pixels wide, soft edge
    delta = rng.uniform(0.15, 0.40) * rng.choice([-1, 1])
    return img + delta * weight, weight > 0.4


def _stain(img, rng):
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    cx, cy = rng.uniform(12, SIZE - 12, 2)
    radius = rng.uniform(4, 8)
    weight = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * (radius / 1.8) ** 2))
    delta = rng.uniform(0.12, 0.30) * rng.choice([-1, 1])
    return img + delta * weight, weight > 0.25


def _hole(img, rng):
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    cx, cy = rng.uniform(10, SIZE - 10, 2)
    radius = rng.uniform(2.5, 5.0)
    dist = np.hypot(x - cx, y - cy)
    out = np.where(dist < radius, 0.1, img)                               # dark hole
    out = np.where((dist >= radius) & (dist < radius + 1.2), img + 0.15, out)  # lighter rim
    return out, dist < radius + 1.2


def _patch(img, rng, texture):
    """A blob of surface with the WRONG STRUCTURE but the same brightness: metal streaks turn vertical, the fabric
    weave is shifted by half a period (light and dark squares swap), the concrete grain becomes finer.
    Looking at brightness alone cannot find it: the model has to know how the surface is built."""
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    cx, cy = rng.uniform(14, SIZE - 14, 2)
    radius = rng.uniform(7, 12)
    weight = np.clip((radius - np.hypot(x - cx, y - cy)) / 2.0, 0, 1)     # soft edge, about 2 pixels
    if texture == "metal":
        other = normal("metal", rng).T.astype(float)
    elif texture == "fabric":
        other = np.roll(img, 3, axis=1)
    else:
        other = 0.5 + 0.09 * _noise(rng, 1.2) + 0.04 * _noise(rng, 0.8)
    return (1 - weight) * img + weight * other, weight > 0.5


_MAKERS = {"scratch": lambda img, rng, _t: _scratch(img, rng), "stain": lambda img, rng, _t: _stain(img, rng),
           "hole": lambda img, rng, _t: _hole(img, rng), "patch": _patch}


def defective(texture: str, kind: str, rng: np.random.Generator):
    """A surface with one defect. Returns (image, mask of the damaged pixels)."""
    img, mask = _MAKERS[kind](normal(texture, rng).astype(float), rng, texture)
    return np.clip(img, 0, 1).astype(np.float32), mask


def make_set(texture: str, n_normal: int, n_per_defect: int, seed: int):
    """Returns images (N,64,64), masks (N,64,64 bool), kinds (N strings: 'good', 'scratch', ...)."""
    rng = np.random.default_rng(seed)
    images, masks, kinds = [], [], []
    for _ in range(n_normal):
        images.append(normal(texture, rng))
        masks.append(np.zeros((SIZE, SIZE), bool))
        kinds.append("good")
    for kind in DEFECTS:
        for _ in range(n_per_defect):
            img, mask = defective(texture, kind, rng)
            images.append(img)
            masks.append(mask)
            kinds.append(kind)
    return np.stack(images), np.stack(masks), np.array(kinds)
