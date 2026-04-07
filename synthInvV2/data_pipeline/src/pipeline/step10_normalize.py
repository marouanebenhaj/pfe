"""
Step 10: Normalize all splits.

Computes per-scale Z-score stats (fine/mid/coarse) from each split's train set,
then applies them to train/eval/test.
"""
from pathlib import Path
import json

from src.utils.logger import get_logger
from config.file_paths import SPLITS_DIR
from src.preprocessing.normalize import (
    compute_mel_stats_from_paths,
    save_mel_stats,
    load_mel_stats,
    normalize_row,
    read_jsonl,
    copy_param_config_to_disk,
    SCALE_NAMES,
)

logger = get_logger(__name__)


def step10_normalize(recompute_stats: bool = False) -> bool:
    split_dirs = sorted([
        d for d in SPLITS_DIR.iterdir()
        if d.is_dir() and d.name.startswith("split_")
    ])

    if not split_dirs:
        logger.error(f"No split_* directories found in {SPLITS_DIR}")
        return False

    logger.info(f"Found {len(split_dirs)} splits.")

    for split_dir in split_dirs:
        logger.info(f"=== Processing {split_dir.name} ===")

        # Output directories
        norm_spec_dir = split_dir / "normalized_spectrograms"
        norm_harm_dir = split_dir / "normalized_harmonics"
        norm_spec_dir.mkdir(parents=True, exist_ok=True)
        norm_harm_dir.mkdir(parents=True, exist_ok=True)

        # Persist config for inference
        copy_param_config_to_disk(split_dir / "param_scalers.json")

        # ── Compute or load per-scale stats ──────────────────────────────
        scale_stats = {}
        train_jsonl = split_dir / "train.jsonl"

        for scale in SCALE_NAMES:
            stats_path = split_dir / f"mel_stats_{scale}.npz"

            if recompute_stats or not stats_path.exists():
                if not train_jsonl.exists():
                    logger.warning(f"  No train.jsonl in {split_dir.name}. Skipping stats for {scale}.")
                    continue
                logger.info(f"  Computing mel stats for scale='{scale}'...")
                train_rows = read_jsonl(train_jsonl)
                paths = [r[f"spec_{scale}_path"] for r in train_rows if f"spec_{scale}_path" in r]
                if not paths:
                    logger.warning(f"  No spec_{scale}_path entries — skipping.")
                    continue
                mean, std = compute_mel_stats_from_paths(paths)
                save_mel_stats(stats_path, mean, std)
                logger.info(f"  Saved stats → {stats_path}")
                scale_stats[scale] = (mean, std)
            else:
                logger.info(f"  Loading stats for scale='{scale}' from {stats_path}")
                mean, std = load_mel_stats(stats_path)
                scale_stats[scale] = (mean, std)

        if not scale_stats:
            logger.error(f"  No scale stats computed for {split_dir.name} — skipping.")
            continue

        # ── Normalize each partition ──────────────────────────────────────
        for s_name in ("train", "eval", "test"):
            in_j  = split_dir / f"{s_name}.jsonl"
            out_j = split_dir / f"{s_name}_norm.jsonl"

            if not in_j.exists():
                logger.warning(f"  {s_name}.jsonl not found — skipping.")
                continue

            # Resume: collect already-processed preset_ids
            done_ids: set = set()
            if out_j.exists():
                for r in read_jsonl(out_j):
                    pid = r.get("preset_id")
                    # Only count as done if all 3 scale norm paths exist
                    all_exist = all(
                        r.get(f"spec_{sc}_norm_path") and
                        Path(r[f"spec_{sc}_norm_path"]).exists()
                        for sc in SCALE_NAMES if sc in scale_stats
                    )
                    if pid and all_exist:
                        done_ids.add(pid)

            all_rows = read_jsonl(in_j)
            to_process = [r for r in all_rows if r.get("preset_id") not in done_ids]

            if not to_process:
                logger.info(f"  {s_name}: already normalized. Skipping.")
                continue

            logger.info(f"  {s_name}: normalizing {len(to_process)} rows...")
            mode = "a" if done_ids else "w"

            with out_j.open(mode, encoding="utf-8") as f:
                for i, row in enumerate(to_process):
                    try:
                        norm_row = normalize_row(
                            row,
                            scale_stats=scale_stats,
                            out_spec_dir=norm_spec_dir,
                            out_harm_dir=norm_harm_dir,
                        )
                        f.write(json.dumps(norm_row, ensure_ascii=False) + "\n")
                        if (i + 1) % 2000 == 0:
                            f.flush()
                            logger.info(f"    {i+1}/{len(to_process)}")
                    except Exception as e:
                        logger.error(f"    Failed {row.get('preset_id')}: {e}")

    logger.info("Step 10: Normalization complete.")
    return True


if __name__ == "__main__":
    step10_normalize(recompute_stats=True)
