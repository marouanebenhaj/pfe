"""
Step 6: Silence filtering.

Since pfe already rendered and filtered audio, we reuse its output directly:
  - If pfe/combined_no_silence.jsonl exists → copy it to V2's DATASET_DIR (fast path)
  - Otherwise → run silence filter on pfe/combined_dataset.jsonl (fallback)

The audio_file_path field in each row may reference old absolute paths, but
step7 resolves audio by filename from PFE_AUDIO_DIR, so path values don't matter.
"""
import shutil
from pathlib import Path

from src.preprocessing.silence import filter_silent_jsonl
from src.utils.logger import get_logger
from config.vital_config import MIDI_INFO
from config.file_paths import (
    DATASET_DIR,
    PFE_NO_SILENCE_JSONL,
    PFE_COMBINED_JSONL,
)

logger = get_logger(__name__)

_V2_NO_SILENCE = DATASET_DIR / "combined_no_silence.jsonl"
_V2_COMBINED   = DATASET_DIR / "combined_dataset.jsonl"


def run_step6_filter_silence(
    rms_db_threshold: float = -50.0,
    min_active_ratio: float = 0.02,
) -> tuple:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    # ── Fast path: reuse pfe's already-filtered JSONL ────────────────────────
    if PFE_NO_SILENCE_JSONL.exists():
        logger.info(f"Step6: Reusing pfe's silence-filtered JSONL → {_V2_NO_SILENCE}")
        shutil.copy2(PFE_NO_SILENCE_JSONL, _V2_NO_SILENCE)
        n_lines = sum(1 for _ in _V2_NO_SILENCE.open("r", encoding="utf-8") if _.strip())
        logger.info(f"Step6: Copied {n_lines} rows.")
        return n_lines, 0

    # ── Fallback: filter pfe's raw combined dataset ───────────────────────────
    if PFE_COMBINED_JSONL.exists():
        logger.info(f"Step6: Running silence filter on {PFE_COMBINED_JSONL}")
        sr = MIDI_INFO["SAMPLE_RATE"]
        kept, skipped = filter_silent_jsonl(
            str(PFE_COMBINED_JSONL),
            str(_V2_NO_SILENCE),
            sr_target=sr,
            rms_db_threshold=rms_db_threshold,
            min_active_ratio=min_active_ratio,
        )
        logger.info(f"Step6: kept={kept}, skipped={skipped}")
        return kept, skipped

    logger.error(
        "Step6: Neither pfe combined_no_silence.jsonl nor combined_dataset.jsonl found.\n"
        f"  Looked for:\n  {PFE_NO_SILENCE_JSONL}\n  {PFE_COMBINED_JSONL}"
    )
    return 0, 0


if __name__ == "__main__":
    run_step6_filter_silence()
