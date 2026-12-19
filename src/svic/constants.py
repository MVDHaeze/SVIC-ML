import os
from pathlib import Path
import random

# DIR
_env_root = os.environ.get("ROOT_DIR")
if _env_root:
    ROOT_DIR = Path(_env_root)
else:
    ROOT_DIR = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").exists()
        ),
        Path.cwd(),
    )
KAGGLE_DATA_IN = "dansbecker/food-101"
DATA_RAW_DIR = ROOT_DIR / "data/01_raw"
DATA_IMG_DIR = DATA_RAW_DIR / "food-101/food-101/images"
DATA_INT_DIR = ROOT_DIR / "data/02_int"
DATA_PROC_DIR = ROOT_DIR / "data/03_processed"
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_model.pt"
MISCLASS_DIR = ROOT_DIR / "data/03_misclassified"

# SAMPLING
SEED = 42
IMG_CLASSES = ["hot_dog"]
IMG_EXT = {".jpg", ".jpeg", ".png"}
RNG = random.Random(SEED)

# CNN
CLASSES = ["hot_dog", "not_hot_dog"]
IMG_INTPUT_SIZE = 224
BATCH_SIZE = 32
MAX_EPOCHS = 50
LEARNING_RATE = 1e-5
TRAIN_VAL_SPLIT = 0.3
PATIENCE = 7

# FASTAPI
MAX_FILE_MB = float(os.getenv("MAX_FILE_MB", "5"))
MAX_FILES = int(os.getenv("MAX_FILES", "10"))
MAX_PIXELS = int(os.getenv("MAX_PIXELS", str(25_000_000)))
ALLOWED_FORMATS = {"JPEG", "PNG"}
MAX_FILE_BYTES = int(MAX_FILE_MB * 1024 * 1024)
MAX_REQUEST_BYTES = MAX_FILE_BYTES * MAX_FILES + 64 * 1024
