"""
Honest evaluation on images the models have never seen (test seed, never used to choose settings).

Questions answered, for each surface and each method:
  1. Image level: can it tell a good surface from a damaged one? (AUROC: 1.0 perfect, 0.5 = tossing a coin)
  2. Which defect types does it find? (AUROC of good vs each defect type)
  3. Pixel level: does the anomaly map point at the damaged pixels? (pixel AUROC)
  4. In practice: with an alarm threshold that lets 5% of good validation images through as false alarms,
     what share of defects is caught, and what share of good test images raises an alarm?
Confidence intervals: 1000 bootstrap re-draws of the test images, the SAME draws for every method (paired comparison).
"""

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from . import config
from .detectors import ConvAE, MeanImage, PCA, image_score
from .synth import DEFECTS, TEXTURES, make_set


def bootstrap_auroc(labels: np.ndarray, scores: dict, rounds: int = 1000, seed: int = 0) -> dict:
    """{method: array of AUROC values}, one per re-draw; the draws are shared by all methods."""
    rng = np.random.default_rng(seed)
    out = {name: [] for name in scores}
    while len(out[next(iter(out))]) < rounds:
        idx = rng.integers(0, len(labels), len(labels))
        if labels[idx].min() == labels[idx].max():
            continue  # a re-draw with a single class cannot be scored
        for name, s in scores.items():
            out[name].append(roc_auc_score(labels[idx], s[idx]))
    return {name: np.array(v) for name, v in out.items()}


def _interval(values: np.ndarray):
    return [float(x) for x in np.percentile(values, [2.5, 97.5])]


def alarm_threshold(good_scores: np.ndarray) -> float:
    """Score above which an image raises an alarm: 5% of good validation images would."""
    return float(np.quantile(good_scores, 1 - config.FALSE_ALARM_RATE))


def evaluate_texture(texture: str, log=print):
    train, _, _ = make_set(texture, config.N_TRAIN, 0, config.SEED_TRAIN)
    val_good, _, _ = make_set(texture, config.N_VAL_GOOD, 0, config.SEED_VAL)
    images, masks, kinds = make_set(texture, config.N_TEST_GOOD, config.N_TEST_PER_DEFECT, config.SEED_TEST)
    labels = (kinds != "good").astype(int)
    detectors = [MeanImage().fit(train), PCA().fit(train), ConvAE.load(config.MODELS / f"ae_{texture}.pt")]
    detectors[2].name = "Conv autoencoder"
    scores, maps, results, thresholds = {}, {}, {}, {}
    for det in detectors:
        maps[det.name] = det.anomaly_maps(images)
        scores[det.name] = image_score(maps[det.name])
        thresholds[det.name] = alarm_threshold(image_score(det.anomaly_maps(val_good)))
    boot = bootstrap_auroc(labels, scores)
    for det in detectors:
        s, name = scores[det.name], det.name
        alarm = s > thresholds[name]
        results[name] = {
            "image_auroc": float(roc_auc_score(labels, s)), "image_auroc_95ci": _interval(boot[name]),
            "by_defect_auroc": {k: float(roc_auc_score(np.r_[np.zeros((kinds == "good").sum()), np.ones((kinds == k).sum())],
                                                       np.r_[s[kinds == "good"], s[kinds == k]])) for k in DEFECTS},
            "pixel_auroc": float(roc_auc_score(masks.ravel(), maps[name].ravel())),
            "false_alarm_rate": float(alarm[kinds == "good"].mean()),
            "detection_rate": {k: float(alarm[kinds == k].mean()) for k in DEFECTS}}
        log(f"{texture:9} {name:18} image AUROC {results[name]['image_auroc']:.3f}  pixel AUROC {results[name]['pixel_auroc']:.3f}")
    diff = boot["Conv autoencoder"] - boot["PCA (linear)"]
    results["autoencoder_minus_pca_image_auroc"] = {"mean": float(diff.mean()), "95ci": _interval(diff)}
    # one example of each defect type, for the pictures
    examples = {}
    for k in DEFECTS:
        i = int(np.flatnonzero(kinds == k)[0])
        examples[k] = {"image": images[i], "mask": masks[i], "maps": {n: maps[n][i] for n in maps}}
    return results, examples, thresholds


def run_all(log=print):
    from . import plot
    config.DOCS.mkdir(exist_ok=True)
    results, examples, thresholds = {}, {}, {}
    for texture in TEXTURES:
        results[texture], examples[texture], thresholds[texture] = evaluate_texture(texture, log)
    methods = [m for m in results[TEXTURES[0]] if not m.startswith("autoencoder_")]
    results["mean_over_surfaces"] = {m: float(np.mean([results[t][m]["image_auroc"] for t in TEXTURES])) for m in methods}
    (config.DOCS / "results.json").write_text(json.dumps(results, indent=2))
    plot.plot_heatmaps(examples, thresholds, config.DOCS / "heatmaps.png")
    plot.plot_auroc(results, config.DOCS / "auroc_by_defect.png")
    log(json.dumps(results["mean_over_surfaces"], indent=1))
