# src/pipeline/step10_normalize.py

from pathlib import Path
from src.utils.logger import get_logger

from config.file_paths import (
    TRAIN_DIR, TEST_EVAL_DIR,
    NORM_STATS_PATH, NORM_SPECTROGRAMS_DIR, PARAM_SCALERS_PATH,
)
TRAIN_JSONL=Path(TRAIN_DIR) / "train.jsonl"
EVAL_JSONL=Path(TEST_EVAL_DIR) / "eval.jsonl"
TEST_JSONL=Path(TEST_EVAL_DIR) / "test.jsonl"
TRAIN_NORM_JSONL=Path(TRAIN_DIR)/ "train_norm.jsonl"
EVAL_NORM_JSONL=Path(TEST_EVAL_DIR)/ "eval_norm.jsonl"
TEST_NORM_JSONL=Path(TEST_EVAL_DIR)/ "test_norm.jsonl"
from src.preprocessing.normalize import (
    compute_and_save_train_mel_stats,
    load_spectrogram_stats,
    apply_normalization_to_split,
    copy_param_config_to_disk,
)

logger = get_logger(__name__)

def step10_normalize(recompute_stats: bool = False) -> bool:
    """
    - If recompute_stats=True: compute Mel mean/std on TRAIN_JSONL and save to NORM_STATS_PATH.
      Else: load existing stats from NORM_STATS_PATH.
    - Apply normalization to train/eval/test, writing *_norm.jsonl and saving normalized spectrograms
      under NORM_SPECTROGRAMS_DIR with *_norm.npy suffix.
    - Persist a JSON copy of NORMALIZATION_CONFIG for inference use (PARAM_SCALERS_PATH).
    """
    # 1) Spectrogram stats (train-only)
    if recompute_stats:
        mel_mean, mel_std = compute_and_save_train_mel_stats(TRAIN_JSONL, NORM_STATS_PATH)
    else:
        stats = load_spectrogram_stats(NORM_STATS_PATH)
        mel_mean, mel_std = stats["mel_mean"], stats["mel_std"]

    # 2) Ensure param config is saved for inference
    copy_param_config_to_disk(PARAM_SCALERS_PATH)

    # 3) Apply to each split
    apply_normalization_to_split(TRAIN_JSONL, TRAIN_NORM_JSONL, mel_mean, mel_std, NORM_SPECTROGRAMS_DIR)
    apply_normalization_to_split(EVAL_JSONL,  EVAL_NORM_JSONL,  mel_mean, mel_std, NORM_SPECTROGRAMS_DIR)
    apply_normalization_to_split(TEST_JSONL,  TEST_NORM_JSONL,  mel_mean, mel_std, NORM_SPECTROGRAMS_DIR)

    logger.info("[step10] Normalization complete.")
    return True


if __name__ == "__main__":
    step10_normalize()
