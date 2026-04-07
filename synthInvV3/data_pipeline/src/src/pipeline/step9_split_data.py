"""
Step 9 (V3): Single preset-level train/val/test split.

V3 change vs V2:
  - No k-fold CV. One split is enough at 127k samples.
  - Split is done at the PRESET level (all renders of a preset go to the
    same partition) to prevent leakage from multi-MIDI rendering.
  - Ratios: 80% train / 10% val / 10% test.
"""
from pathlib import Path
import os

from config.file_paths import DATASET_DIR, SPLITS_DIR
from src.utils.logger import get_logger
from src.preprocessing.train_test_split import split_from_file

logger = get_logger(__name__)


def run_step9_multi_split(
    source_filename: str = "combined_with_specs_numeric.jsonl",
    train_filename:  str = "train.jsonl",
    eval_filename:   str = "eval.jsonl",
    test_filename:   str = "test.jsonl",
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    test_ratio:  float = 0.10,
    seed: int = 42,
    # legacy params — accepted but unused (no k-fold in V3)
    num_splits: int = 1,
    base_seed: int = 42,
    min_train_per_bucket: int = 1,
) -> bool:
    source_path = Path(DATASET_DIR) / source_filename
    if not source_path.exists():
        logger.error(f"Source file not found: {source_path}")
        return False

    split_dir = SPLITS_DIR / "split_0"
    os.makedirs(split_dir, exist_ok=True)

    logger.info("Step 9 (V3): single 80/10/10 preset-level split -> split_0/")

    ok = split_from_file(
        source_path = source_path,
        train_out   = split_dir / train_filename,
        eval_out    = split_dir / eval_filename,
        test_out    = split_dir / test_filename,
        train_ratio = train_ratio,
        val_ratio   = val_ratio,
        test_ratio  = test_ratio,
        seed        = seed,
    )

    if ok:
        logger.info(f"Split written to {split_dir}")
    else:
        logger.error("Step 9 failed.")
    return ok


if __name__ == "__main__":
    run_step9_multi_split()
