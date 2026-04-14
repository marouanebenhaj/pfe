"""
Step 6: Silence filtering — same logic as synthInvV1/data_pipeline/src/pipeline/step6.

Reads synthInvV1's combined_dataset.jsonl (V2 + step5b multi-MIDI renders),
filters silent clips using per-timbre RMS/activity thresholds,
writes combined_no_silence.jsonl to V3's dataset directory.
"""
from pathlib import Path

from src.preprocessing.silence import filter_silent_jsonl
from src.utils.logger import get_logger
from config.file_paths import DATASET_DIR, PFE_COMBINED_JSONL, PFE_AUDIO_DIR

logger = get_logger(__name__)


def run_step6_filter_silence(
    rms_db_threshold: float = -50.0,
    min_active_ratio: float = 0.02,
) -> tuple:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    in_jsonl  = PFE_COMBINED_JSONL
    out_jsonl = DATASET_DIR / "combined_no_silence.jsonl"

    if not in_jsonl.exists():
        logger.error(f"Step6: Source not found: {in_jsonl}")
        return 0, 0

    kept, skipped = filter_silent_jsonl(
        str(in_jsonl),
        str(out_jsonl),
        sr_target=None,
        rms_db_threshold=rms_db_threshold,
        min_active_ratio=min_active_ratio,
        audio_dir=str(PFE_AUDIO_DIR),
    )
    logger.info(f"Step6: kept={kept}, skipped={skipped}")
    return kept, skipped


if __name__ == "__main__":
    run_step6_filter_silence()
