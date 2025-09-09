from pathlib import Path
from config.file_paths import DATASET_DIR, TRAIN_DIR, TEST_EVAL_DIR
from src.utils.logger import get_logger
from src.preprocessing.train_test_split import split_from_file
import os
logger = get_logger(__name__)


def run_step9_split_data(
    source_filename: str = "combined_with_specs_numeric.jsonl",
    train_filename: str = "train.jsonl",
    eval_filename: str  = "eval.jsonl",
    test_filename: str  = "test.jsonl",
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
    min_train_per_bucket: int = 1,
) -> bool:
    """
    Split DATASET_DIR/source_filename into:
      - TRAIN_DIR/train_filename
      - TEST_EVAL_DIR/eval_filename
      - TEST_EVAL_DIR/test_filename
    using stratification by (timbre × octave).
    """
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(TEST_EVAL_DIR, exist_ok=True)
    source_path = Path(DATASET_DIR) / source_filename
    train_out   = Path(TRAIN_DIR) / train_filename
    eval_out    = Path(TEST_EVAL_DIR) / eval_filename
    test_out    = Path(TEST_EVAL_DIR) / test_filename

    logger.info(
        f"[step8] Splitting from {source_path} -> "
        f"{train_out.name} (TRAIN_DIR), {eval_out.name} & {test_out.name} (TEST_EVAL_DIR)"
    )

    ok = split_from_file(
        source_path=source_path,
        train_out=train_out,
        eval_out=eval_out,
        test_out=test_out,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        min_train_per_bucket=min_train_per_bucket,
        log_breakdown=True,
    )

    if ok:
        logger.info("[step8] Split complete.")
    else:
        logger.error("[step8] Split failed.")

    return ok


if __name__ == "__main__":
    run_step9_split_data()
