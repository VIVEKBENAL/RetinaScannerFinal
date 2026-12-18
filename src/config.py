"""Central configuration and constants for the DR screening prototype."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_CSV_PATH = DATA_DIR / "train.csv"
TRAIN_IMAGES_DIR = DATA_DIR / "train_images"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_REPORT_PATH = ARTIFACTS_DIR / "data_report.json"
SPLITS_CSV_PATH = ARTIFACTS_DIR / "splits.csv"
BEST_MODEL_PATH = ARTIFACTS_DIR / "best_model.pt"
TRAIN_HISTORY_PATH = ARTIFACTS_DIR / "train_history.json"
EVAL_METRICS_PATH = ARTIFACTS_DIR / "eval_metrics.json"

IMAGE_SIZE = 224
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

REFER_MIN_DIAGNOSIS = 2
SUPPORTED_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DISCLAIMER_TEXT = (
    "Screening aid only, not a diagnosis. "
    "People with diabetes need regular eye exams whatever this result says."
)
