import json
import numpy as np
import soundfile as sf
import librosa
from src.utils.logger import get_logger

logger = get_logger(__name__)

def is_silent_wav(
    path: str,
    sr_target: int = None,
    rms_db_threshold: float = -50.0,
    min_active_ratio: float = 0.02,
    frame_length: int = 2048,
    hop_length: int = 512,
):
    """
    Returns (is_silent: bool, mean_rms_db: float, active_ratio: float)

    - Reads WAV (stereo safe), converts to mono
    - Optional resample to sr_target
    - Computes frame RMS, converts to dB
    - active_ratio = fraction of frames above rms_db_threshold
    - Silent if active_ratio < min_active_ratio
    """
    y, sr = sf.read(path, always_2d=False)
    if y.ndim == 2:  # stereo -> mono
        y = np.mean(y, axis=1)
    if sr_target and sr != sr_target:
        y = librosa.resample(y, orig_sr=sr, target_sr=sr_target)
        sr = sr_target

    rms = librosa.feature.rms(
        y=y, frame_length=frame_length, hop_length=hop_length, center=True
    )[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-9, ref=1.0)

    active_ratio = float((rms_db > rms_db_threshold).sum() / max(1, rms_db.size))
    mean_rms_db = float(np.mean(rms_db))
    is_silent = active_ratio < min_active_ratio
    return is_silent, mean_rms_db, active_ratio


def filter_silent_jsonl(
    input_jsonl_path: str,
    output_jsonl_path: str,
    sr_target: int = None,
    rms_db_threshold: float = -50.0,
    min_active_ratio: float = 0.02,
):
    """
    Reads input JSONL, checks each row's audio_file_path for silence, and writes only non-silent rows to output.
    Adds 'silence_rms_db' and 'silence_active_ratio' to kept rows.
    """
    kept = 0
    skipped = 0

    logger.info(
        f"[silence] Start filtering | in={input_jsonl_path} out={output_jsonl_path} "
        f"thr={rms_db_threshold}dB min_active={min_active_ratio}"
    )

    with open(input_jsonl_path, "r", encoding="utf-8") as fin, open(
        output_jsonl_path, "w", encoding="utf-8"
    ) as fout:
        for i, line in enumerate(fin, 1):
            try:
                row = json.loads(line)
                wav_path = row.get("audio_file_path")
                if not wav_path:
                    skipped += 1
                    continue

                silent, mean_db, active_ratio = is_silent_wav(
                    wav_path,
                    sr_target=sr_target,
                    rms_db_threshold=rms_db_threshold,
                    min_active_ratio=min_active_ratio,
                )

                if silent:
                    skipped += 1
                else:
                    row["silence_rms_db"] = mean_db
                    row["silence_active_ratio"] = active_ratio
                    fout.write(json.dumps(row) + "\n")
                    kept += 1

                if i % 200 == 0:
                    logger.info(f"[silence] processed={i} kept={kept} skipped={skipped}")

            except Exception as e:
                logger.error(f"[silence] line {i} failed: {e}")
                skipped += 1

    logger.info(f"[silence] DONE kept={kept} skipped={skipped} → {output_jsonl_path}")
    return kept, skipped
