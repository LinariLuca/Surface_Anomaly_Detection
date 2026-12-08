"""
Three ways to find defects, all trained on GOOD surfaces only. Each one rebuilds what a good surface should look like;
where the rebuilt picture differs from the real one, something is wrong ("anomaly map").

  MeanImage  - the average of the good images (simplest possible idea)
  PCA        - a linear rebuild from 64 main patterns (the classic statistical method)
  ConvAE     - a convolutional autoencoder (a small neural network: squeeze the image into 64 numbers, then rebuild it)
"""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch import nn

from .synth import SIZE

SMOOTH = 2.0  # blur of the error map: a defect is a blob, isolated noisy pixels are not


def _error_map(images: np.ndarray, rebuilt: np.ndarray) -> np.ndarray:
    squared = (images - rebuilt) ** 2
    return np.stack([gaussian_filter(m, SMOOTH) for m in squared])


class MeanImage:
    name = "Mean image"

    def fit(self, images, **_):
        self.mean = images.mean(axis=0)
        return self

    def anomaly_maps(self, images):
        return _error_map(images, self.mean[None])


class PCA:
    name = "PCA (linear)"

    def __init__(self, components: int = 64):
        self.components = components

    def fit(self, images, **_):
        flat = images.reshape(len(images), -1).astype(np.float64)
        self.mean = flat.mean(axis=0)
        _, _, vt = np.linalg.svd(flat - self.mean, full_matrices=False)
        self.basis = vt[:self.components]
        return self

    def anomaly_maps(self, images):
        flat = images.reshape(len(images), -1).astype(np.float64) - self.mean
        rebuilt = (flat @ self.basis.T) @ self.basis + self.mean
        return _error_map(images, rebuilt.reshape(images.shape).astype(np.float32))


class _Net(nn.Module):
    """64x64 -> convolutions -> `latent` numbers for the WHOLE image -> convolutions -> 64x64.
    The code is global and small, so the network cannot simply copy a local defect: it can only draw what a
    normal surface looks like."""

    def __init__(self, latent: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 8 * 8, latent))
        self.expand = nn.Sequential(nn.Linear(latent, 64 * 8 * 8), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, 2, 1))

    def forward(self, x):
        return self.decoder(self.expand(self.encoder(x)).view(-1, 64, 8, 8))


class ConvAE:
    name = "Conv autoencoder"

    def __init__(self, epochs: int = 30, batch: int = 64, lr: float = 2e-3, seed: int = 0, latent: int = 64):
        self.epochs, self.batch, self.lr, self.seed, self.latent = epochs, batch, lr, seed, latent
        self.net, self.losses = _Net(latent), []

    def fit(self, images, log=None):
        torch.manual_seed(self.seed)
        self.net = _Net(self.latent)
        data = torch.from_numpy(images)[:, None]
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        generator = torch.Generator().manual_seed(self.seed)
        self.losses = []
        for epoch in range(self.epochs):
            order, total = torch.randperm(len(data), generator=generator), 0.0
            for i in range(0, len(data), self.batch):
                x = data[order[i:i + self.batch]]
                loss = nn.functional.mse_loss(self.net(x), x)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(x)
            self.losses.append(total / len(data))
            if log:
                log(f"  epoch {epoch + 1}/{self.epochs}  loss {self.losses[-1]:.5f}")
        return self

    @torch.no_grad()
    def rebuild(self, images):
        self.net.eval()
        return self.net(torch.from_numpy(images)[:, None])[:, 0].numpy()

    def anomaly_maps(self, images):
        return _error_map(images, self.rebuild(images))

    def save(self, path):
        torch.save({"state": self.net.state_dict(), "latent": self.latent}, path)

    @classmethod
    def load(cls, path):
        blob = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(latent=blob["latent"])
        model.net.load_state_dict(blob["state"])
        model.net.eval()
        return model


def image_score(maps: np.ndarray) -> np.ndarray:
    """One number per image: the strongest spot of its anomaly map."""
    return maps.reshape(len(maps), -1).max(axis=1)
