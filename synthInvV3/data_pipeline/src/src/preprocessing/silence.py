import json
import numpy as np
import soundfile as sf
import librosa
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Per-timbre thresholds
TIMBRE_THRESHOLDS = {
    "percs":  {"rms_db_threshold": -50.0, "min_active_ratio": 0.002, "peak_db_threshold": -30.0},
    "bass":   {"rms_db_threshold": -50.0, "min_active_ratio": 0.02,  "peak_db_threshold": -28.0},
    "lead":   {"rms_db_threshold": -50.0, "min_active_ratio": 0.02,  "peak_db_threshold": -28.0},
    "pad":    {"rms_db_threshold": -55.0, "min_active_ratio": 0.015, "peak_db_threshold": -30.0},
    "random": {"rms_db_threshold": -50.0, "min_active_ratio": 0.01,  "peak_db_threshold": -30.0},
}

def is_silent_wav(
    path: str,
    sr_target: int | None = None,
    rms_db_threshold: float = -50.0,
    min_active_ratio: float = 0.02,
    peak_db_threshold: float = -30.0,
    frame_length: int = 512,
    hop_length: int = 128,
):
    y, sr = sf.read(path, always_2d=False)
    if isinstance(y, np.ndarray) and y.ndim == 2:
        y = y.mean(axis=1)

    if sr_target and sr != sr_target:
        y = librosa.resample(y, orig_sr=sr, target_sr=sr_target)
        sr = sr_target

    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length, center=True)[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-9, ref=1.0)

    max_rms_db = float(rms_db.max()) if rms_db.size else -120.0
    peak_amp = float(np.max(np.abs(y))) if y.size else 0.0
    peak_amp_db = 20.0 * np.log10(max(peak_amp, 1e-9) / 1.0)

    active_ratio = float((rms_db > rms_db_threshold).sum() / max(1, rms_db.size))
    mean_rms_db = float(np.mean(rms_db)) if rms_db.size else -120.0

    active_ok = active_ratio >= min_active_ratio
    peak_ok = (max_rms_db >= peak_db_threshold) or (peak_amp_db >= peak_db_threshold)

    is_silent = not (active_ok or peak_ok)
    return is_silent, mean_rms_db, active_ratio, max_rms_db, peak_amp_db


def filter_silent_jsonl(
    input_jsonl_path: str,
    output_jsonl_path: str,
    sr_target: int | None = None,
    rms_db_threshold: float = -50.0,
    min_active_ratio: float = 0.02,
    peak_db_threshold: float = -30.0,
    frame_length: int = 512,
    hop_length: int = 128,
    audio_dir: str | None = None,
):
    """
    If audio_dir is provided, resolves each row's audio by filename only
    (ignoring the stored path prefix). This handles rows rendered on a
    different machine where the absolute path no longer exists.
    """
    from pathlib import Path as _Path
    kept = 0
    skipped = 0

    logger.info(
        f"[silence] Start | in={input_jsonl_path} out={output_jsonl_path} "
        f"default_thr={rms_db_threshold}dB default_min_active={min_active_ratio}"
    )

    with open(input_jsonl_path, "r", encoding="utf-8") as fin, \
         open(output_jsonl_path, "w", encoding="utf-8") as fout:
        for i, line in enumerate(fin, 1):
            try:
                row = json.loads(line)
                stored_path = row.get("audio_file_path")
                if audio_dir and stored_path:
                    wav_path = str(_Path(audio_dir) / _Path(stored_path).name)
                else:
                    wav_path = stored_path
                preset_id = row.get("preset_id", f"line{i}")
                timbre = (row.get("timbre") or "").lower()

                if not wav_path:
                    skipped += 1
                    logger.warning(f"[silence] Skipped {preset_id}: no audio_file_path")
                    continue

                tcfg = TIMBRE_THRESHOLDS.get(timbre, {})
                thr = float(tcfg.get("rms_db_threshold", rms_db_threshold))
                min_act = float(tcfg.get("min_active_ratio", min_active_ratio))
                peak_thr = float(tcfg.get("peak_db_threshold", peak_db_threshold))

                silent, mean_db, active_ratio, max_rms_db, peak_amp_db = is_silent_wav(
                    wav_path,
                    sr_target=sr_target,
                    rms_db_threshold=thr,
                    min_active_ratio=min_act,
                    peak_db_threshold=peak_thr,
                    frame_length=frame_length,
                    hop_length=hop_length,
                )

                if silent:
                    skipped += 1
                    logger.warning(
                        f"[silence] Skipped {preset_id} ({timbre}) | "
                        f"mean={mean_db:.1f}dB active={active_ratio:.4f} "
                        f"max_rms={max_rms_db:.1f}dB peak={peak_amp_db:.1f}dB"
                    )
                else:
                    row["silence_rms_db"] = mean_db
                    row["silence_active_ratio"] = active_ratio
                    row["silence_max_rms_db"] = max_rms_db
                    row["silence_peak_db"] = peak_amp_db
                    fout.write(json.dumps(row) + "\n")
                    kept += 1

                if i % 200 == 0:
                    logger.info(f"[silence] processed={i} kept={kept} skipped={skipped}")

            except Exception as e:
                skipped += 1
                logger.error(f"[silence] line {i} failed: {e}")

    logger.info(f"[silence] DONE kept={kept} skipped={skipped} → {output_jsonl_path}")
    return kept, skipped
