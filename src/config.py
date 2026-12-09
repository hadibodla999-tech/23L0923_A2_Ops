"""Central configuration for VisionGuard by Abdul Hadi (23L0923)."""

from pathlib import Path

RANDOM_SEED = 2026
IMAGE_SIZE = 224
MIN_IMAGE_SIDE = 32

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
EVIDENCE_DIR = BASE_DIR / "evidence"
EDA_DIR = EVIDENCE_DIR / "eda"
MODELS_DIR = BASE_DIR / "models"

KAGGLE_DATASET = "cashbowman/ai-generated-images-vs-real-images"
CLASS_NAMES = ["real", "ai"]  # 0 = real, 1 = ai

VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
