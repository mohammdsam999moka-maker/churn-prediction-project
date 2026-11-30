from pathlib import Path

RANDOM_STATE = 42          # one seed for the whole team
TEST_SIZE = 0.20
CV_FOLDS = 5

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

TARGET = "CHURN"           # Orange file: -1 / 1 -> convert to 0 / 1 (1 = churn)
