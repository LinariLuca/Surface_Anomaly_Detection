"""Inspect one image with the trained autoencoder of its surface type."""

from functools import lru_cache

import numpy as np
from PIL import Image

from . import config
from .detectors import ConvAE, image_score
from .evaluate import alarm_threshold
from .synth import SIZE, TEXTURES, make_set


def load_gray(path) -> np.ndarray:
    """Any image file -> 64x64 grey values in [0, 1] (the size the models were trained on)."""
    img = Image.open(path).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


@lru_cache(maxsize=None)
def _model_and_threshold(texture: str):
    if texture not in TEXTURES:
        raise ValueError(f"unknown surface: {texture}")
    model = ConvAE.load(config.MODELS / f"ae_{texture}.pt")
    good, _, _ = make_set(texture, config.N_VAL_GOOD, 0, config.SEED_VAL)
    return model, alarm_threshold(image_score(model.anomaly_maps(good)))


def inspect_array(image: np.ndarray, texture: str) -> dict:
    """{'map', 'score', 'threshold', 'defective'}: the alarm goes off when the strongest spot passes the threshold."""
    model, threshold = _model_and_threshold(texture)
    anomaly = model.anomaly_maps(image[None])[0]
    score = float(anomaly.max())
    return {"map": anomaly, "score": score, "threshold": threshold, "defective": score > threshold}


def heatmap_rgb(anomaly: np.ndarray, threshold: float) -> np.ndarray:
    """uint8 RGB picture of the anomaly map; value 1.0 (alarm level) is orange, 3.0 or more is white-yellow."""
    import matplotlib
    return (matplotlib.colormaps["inferno"](np.clip(anomaly / threshold / 3, 0, 1))[..., :3] * 255).astype(np.uint8)


def inspect_file(path, texture: str, out: str) -> str:
    result = inspect_array(load_gray(path), texture)
    image = (load_gray(path) * 255).astype(np.uint8)
    both = np.concatenate([np.stack([image] * 3, -1), heatmap_rgb(result["map"], result["threshold"])], axis=1)
    Image.fromarray(both).resize((both.shape[1] * 4, both.shape[0] * 4), Image.NEAREST).save(out)
    verdict = "DEFECT SUSPECTED" if result["defective"] else "looks good"
    return f"{verdict} (score {result['score']:.4f}, alarm threshold {result['threshold']:.4f}); picture saved to {out}"
