"""Pictures: where each method sees the defect, and how well each method finds each defect type."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .synth import DEFECTS, TEXTURES

COLORS = {"Mean image": "#9e9e9e", "PCA (linear)": "#1565c0", "Conv autoencoder": "#c62828"}
SHOWN = ["PCA (linear)", "Conv autoencoder"]


def plot_heatmaps(examples: dict, thresholds: dict, path) -> None:
    """Rows = defect types. For each surface: the damaged image (red outline = the real defect), then the anomaly
    map of PCA and of the autoencoder. Maps are divided by each method's alarm threshold: 1 (orange) = alarm."""
    figure, axes = plt.subplots(len(DEFECTS), 3 * len(TEXTURES), figsize=(15, 6.4))
    for r, kind in enumerate(DEFECTS):
        for t, texture in enumerate(TEXTURES):
            e = examples[texture][kind]
            ax = axes[r, 3 * t]
            ax.imshow(e["image"], cmap="gray", vmin=0, vmax=1)
            ax.contour(e["mask"], levels=[0.5], colors="red", linewidths=0.8)
            ax.set_title(f"{texture}: {kind}", fontsize=8)
            for j, method in enumerate(SHOWN):
                ax = axes[r, 3 * t + 1 + j]
                ax.imshow(e["maps"][method] / thresholds[texture][method], cmap="inferno", vmin=0, vmax=3)
                ax.set_title(method, fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def plot_auroc(results: dict, path) -> None:
    figure, axes = plt.subplots(1, len(TEXTURES), figsize=(13, 3.6), sharey=True)
    width = 0.27
    for axis, texture in zip(axes, TEXTURES):
        for i, (method, color) in enumerate(COLORS.items()):
            values = [results[texture][method]["by_defect_auroc"][k] for k in DEFECTS]
            axis.bar(np.arange(len(DEFECTS)) + (i - 1) * width, values, width, label=method, color=color)
        axis.axhline(0.5, color="black", ls=":", lw=1)
        axis.set_xticks(range(len(DEFECTS)))
        axis.set_xticklabels(DEFECTS)
        axis.set_title(texture)
        axis.set_ylim(0.4, 1.02)
    axes[0].set_ylabel("AUROC (0.5 = coin toss)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figure.savefig(path, dpi=130)
    plt.close(figure)
