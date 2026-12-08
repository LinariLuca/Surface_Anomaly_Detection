"""Train one autoencoder per surface, on good images only."""

import time

from . import config
from .detectors import ConvAE
from .synth import make_set


def train_texture(texture: str, log=print) -> ConvAE:
    good, _, _ = make_set(texture, config.N_TRAIN, 0, config.SEED_TRAIN)
    start = time.time()
    model = ConvAE(epochs=config.EPOCHS, latent=config.LATENT).fit(good, log=lambda line: log(f"[{texture}]{line}"))
    config.MODELS.mkdir(exist_ok=True)
    model.save(config.MODELS / f"ae_{texture}.pt")
    log(f"[{texture}] done in {time.time() - start:.0f}s, final loss {model.losses[-1]:.5f}")
    (config.MODELS / f"loss_{texture}.txt").write_text("\n".join(f"{v:.6f}" for v in model.losses))
    return model
