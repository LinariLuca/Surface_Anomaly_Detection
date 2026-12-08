"""Settings shared by training and evaluation. The network settings were chosen on the VALIDATION set (seed 1);
the TEST set (seed 3) was only used for the final numbers."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS, DOCS = ROOT / "models", ROOT / "docs"

N_TRAIN, EPOCHS, LATENT = 3000, 80, 128      # 3000 good images per surface, 128 numbers describe a whole image
SEED_TRAIN, SEED_VAL, SEED_TEST = 0, 1, 3
N_VAL_GOOD = 300                              # good images used to set the alarm threshold
N_TEST_GOOD, N_TEST_PER_DEFECT = 400, 150     # 400 good + 4 defect types x 150 = 1000 test images per surface
FALSE_ALARM_RATE = 0.05                       # alarm threshold: 5% of good validation images would raise an alarm
