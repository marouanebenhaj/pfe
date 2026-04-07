from pathlib import Path
from src.preprocessing.silence import filter_silent_jsonl
from src.utils.logger import get_logger
from config.vital_config import MIDI_INFO  
from config.file_paths import DATASET_DIR

logger = get_logger(__name__)

def run_step6_filter_silence(
    in_jsonl: Path = DATASET_DIR / "combined_dataset.jsonl",
    out_jsonl: Path = DATASET_DIR / "combined_no_silence.jsonl",
    rms_db_threshold: float = -50.0,
    min_active_ratio: float = 0.02,
    resample_to_sr: bool = False,
):
    sr = MIDI_INFO["SAMPLE_RATE"] if resample_to_sr else None
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    kept, skipped = filter_silent_jsonl(
        str(in_jsonl),
        str(out_jsonl),
        sr_target=sr,
        rms_db_threshold=rms_db_threshold,
        min_active_ratio=min_active_ratio,
    )
    logger.info(f"Step6: kept={kept}, skipped={skipped}")
    return kept, skipped

if __name__ == "__main__":
    run_step6_filter_silence(
        DATASET_DIR / "combined_dataset.jsonl",
        DATASET_DIR / "combined_no_silence.jsonl",
        rms_db_threshold=-50.0,
        min_active_ratio=0.02,
        resample_to_sr=False,
    )
