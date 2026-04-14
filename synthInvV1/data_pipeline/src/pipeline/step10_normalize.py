# src/pipeline/step10_normalize.py

from pathlib import Path
from src.utils.logger import get_logger

from config.file_paths import (
    SPLITS_DIR,
)
from src.preprocessing.normalize import (
    compute_and_save_train_mel_stats,
    load_spectrogram_stats,
    apply_normalization_to_split,
    copy_param_config_to_disk,
)

logger = get_logger(__name__)

def step10_normalize(recompute_stats: bool = False) -> bool:
    """
    For each data split directory under SPLITS_DIR:
    - If recompute_stats=True: compute Mel mean/std on the split's train.jsonl and save to norm_stats.json within the split directory.
      Else: load existing stats from the split's norm_stats.json.
    - Apply normalization to the split's train/eval/test sets, writing *_norm.jsonl and saving normalized spectrograms
      under a 'normalized_spectrograms' directory within the split directory.
    - Persist a JSON copy of NORMALIZATION_CONFIG for inference use (param_scalers.json) within the split directory.
    """
    
    split_dirs = [d for d in SPLITS_DIR.iterdir() if d.is_dir()]
    if not split_dirs:
        logger.warning(f"No split directories found in {SPLITS_DIR}. Skipping normalization.")
        return False

    logger.info(f"Found {len(split_dirs)} splits to normalize.")

    for split_dir in split_dirs:
        logger.info(f"--- Normalizing split: {split_dir.name} ---")

        train_jsonl = split_dir / "train.jsonl"
        eval_jsonl = split_dir / "eval.jsonl"
        test_jsonl = split_dir / "test.jsonl"

        train_norm_jsonl = split_dir / "train_norm.jsonl"
        eval_norm_jsonl = split_dir / "eval_norm.jsonl"
        test_norm_jsonl = split_dir / "test_norm.jsonl"

        norm_stats_path = split_dir / "norm_stats.json"
        param_scalers_path = split_dir / "param_scalers.json"
        norm_spectrograms_dir = split_dir / "normalized_spectrograms"
        
        # 1) Spectrogram stats (train-only) for the current split
        if recompute_stats or not norm_stats_path.exists():
            logger.info(f"Recomputing stats for {split_dir.name}...")
            mel_mean, mel_std = compute_and_save_train_mel_stats(train_jsonl, norm_stats_path)
        else:
            logger.info(f"Loading existing stats for {split_dir.name}...")
            stats = load_spectrogram_stats(norm_stats_path)
            mel_mean, mel_std = stats["mel_mean"], stats["mel_std"]

        # 2) Ensure param config is saved for inference for the current split
        copy_param_config_to_disk(param_scalers_path)

        # 3) Apply to each split's data files
        logger.info(f"Applying normalization for {split_dir.name}...")
        apply_normalization_to_split(train_jsonl, train_norm_jsonl, mel_mean, mel_std, norm_spectrograms_dir)
        apply_normalization_to_split(eval_jsonl,  eval_norm_jsonl,  mel_mean, mel_std, norm_spectrograms_dir)
        apply_normalization_to_split(test_jsonl,  test_norm_jsonl,  mel_mean, mel_std, norm_spectrograms_dir)

    logger.info("[step10] Normalization complete for all splits.")
    return True


if __name__ == "__main__":
    step10_normalize(recompute_stats=True)
