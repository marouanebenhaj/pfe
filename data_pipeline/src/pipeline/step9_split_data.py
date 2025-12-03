from pathlib import Path
from config.file_paths import DATASET_DIR, SPLITS_DIR
from src.utils.logger import get_logger
from src.preprocessing.train_test_split import split_from_file
import os

logger = get_logger(__name__)


def run_step9_multi_split(
    num_splits: int = 10,
    source_filename: str = "combined_with_specs_numeric.jsonl",
    train_filename: str = "train.jsonl",
    eval_filename: str = "eval.jsonl",
    test_filename: str = "test.jsonl",
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    base_seed: int = 42,
    min_train_per_bucket: int = 1,
) -> bool:
    """
    Split a source JSONL file into multiple train/eval/test sets, each with a
    different random seed, for cross-validation.

    For each split `i` from 0 to `num_splits - 1`:
      - A directory `SPLITS_DIR/split_i` is created.
      - The source file is split using a unique seed (`base_seed + i`).
      - Files are saved to `split_i/train.jsonl`, `split_i/eval.jsonl`, etc.
    """
    source_path = Path(DATASET_DIR) / source_filename
    if not source_path.exists():
        logger.error(f"Source file not found: {source_path}")
        return False

    logger.info(
        f"Starting multi-split: {num_splits} splits from '{source_filename}' into '{SPLITS_DIR.name}/split_*'."
    )

    all_ok = True
    for i in range(num_splits):
        split_seed = base_seed + i
        split_dir = SPLITS_DIR / f"split_{i}"
        os.makedirs(split_dir, exist_ok=True)

        train_out = split_dir / train_filename
        eval_out = split_dir / eval_filename
        test_out = split_dir / test_filename

        logger.info(f"--- Generating Split {i+1}/{num_splits} (seed={split_seed}) ---")

        ok = split_from_file(
            source_path=source_path,
            train_out=train_out,
            eval_out=eval_out,
            test_out=test_out,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=split_seed,
            min_train_per_bucket=min_train_per_bucket,
            log_breakdown=True,  # Set to False if output is too verbose
        )

        if ok:
            logger.info(f"Successfully created split {i} in {split_dir}")
        else:
            logger.error(f"Failed to create split {i}")
            all_ok = False

    if all_ok:
        logger.info(f"✅ All {num_splits} splits generated successfully.")
    else:
        logger.error("❌ One or more splits failed to generate.")

    return all_ok


if __name__ == "__main__":
    run_step9_multi_split()
