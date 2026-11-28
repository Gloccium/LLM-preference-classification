import os
from pathlib import Path

import torch


# Environment
ROOT_DIR = Path(__file__).resolve().parents[1]
IS_KAGGLE = Path("/kaggle/input").exists()


# Paths
if IS_KAGGLE:

    DATA_DIR = Path(
        "/kaggle/input/llm-classification-finetuning"
    )

    if not DATA_DIR.exists():
        DATA_DIR = Path(
            "/kaggle/input/competitions/"
            "llm-classification-finetuning"
        )

    ARTIFACTS_DIR = Path("/kaggle/working/artifacts")

else:

    DATA_DIR = ROOT_DIR / "data"
    ARTIFACTS_DIR = ROOT_DIR / "artifacts"


DATA_DIR = Path(
    os.getenv("DATA_DIR", str(DATA_DIR))
)

CHECKPOINT_DIR = Path(
    os.getenv(
        "CHECKPOINT_DIR",
        str(ARTIFACTS_DIR / "checkpoints")
    )
)

SUBMISSION_DIR = (
    Path("/kaggle/working")
    if IS_KAGGLE
    else ARTIFACTS_DIR / "submissions"
)


# Reproducibility
SEED = 42


# Device
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


# Model
MODEL_NAME = "microsoft/deberta-v3-base"
NUM_LABELS = 3
MAX_LENGTH = 512


# Validation
N_SPLITS = 5


# Training
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "4"))
GRAD_ACCUM_STEPS = 4

LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

EPOCHS = int(os.getenv("EPOCHS", "3"))


# Optimizer & scheduler
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0


# Early stopping
PATIENCE = 2


# Mixed precision
USE_AMP = DEVICE.type == "cuda"


# Debug
DEBUG = os.getenv(
    "DEBUG",
    "0" if IS_KAGGLE else "1"
) == "1"

DEBUG_SIZE = 256