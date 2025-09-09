import json
import numpy as np
import soundfile as sf
import librosa
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Per-timbre thresholds (tune as needed)
TIMBRE_THRESHOLDS = {
    # keep if (active_ratio >= min_active_ratio) OR (max_rms_db >= peak_db_threshold)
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
    frame_length: int = 512,      # smaller windows catch short hits better
    hop_length: int = 128,
):
    """
    Returns (is_silent: bool, mean_rms_db: float, active_ratio: float, max_rms_db: float, peak_amp_db: float)
    - Active rule: fraction of frames above 'rms_db_threshold'
    - Peak rule: max RMS dB or sample peak in dB above 'peak_db_threshold'
    """
    y, sr = sf.read(path, always_2d=False)
    if isinstance(y, np.ndarray) and y.ndim == 2:
        y = y.mean(axis=1)

    if sr_target and sr != sr_target:
        y = librosa.resample(y, orig_sr=sr, target_sr=sr_target)
        sr = sr_target

    # Frame RMS → dB
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length, center=True)[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-9, ref=1.0)

    # Peak measures
    max_rms_db = float(rms_db.max()) if rms_db.size else -120.0
    peak_amp = float(np.max(np.abs(y))) if y.size else 0.0
    peak_amp_db = 20.0 * np.log10(max(peak_amp, 1e-9) / 1.0)

    # Activity
    active_ratio = float((rms_db > rms_db_threshold).sum() / max(1, rms_db.size))
    mean_rms_db = float(np.mean(rms_db)) if rms_db.size else -120.0

    # Hybrid decision:
    # keep if (enough active frames) OR (peak strong enough)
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
):
    """
    Reads input JSONL, checks each row's audio_file_path for silence, and writes only non-silent rows to output.
    Uses per-row 'timbre' thresholds when available, otherwise uses the function defaults.
    Adds diagnostics: silence_rms_db, silence_active_ratio, silence_max_rms_db, silence_peak_db.
    """
    kept = 0
    skipped = 0

    logger.info(
        f"[silence] Start | in={input_jsonl_path} out={output_jsonl_path} "
        f"default_thr={rms_db_threshold}dB default_min_active={min_active_ratio} default_peak_thr={peak_db_threshold}dB"
    )

    with open(input_jsonl_path, "r", encoding="utf-8") as fin, open(output_jsonl_path, "w", encoding="utf-8") as fout:
        for i, line in enumerate(fin, 1):
            try:
                row = json.loads(line)
                wav_path = row.get("audio_file_path")
                preset_id = row.get("preset_id", f"line{i}")
                timbre = (row.get("timbre") or "").lower()

                if not wav_path:
                    skipped += 1
                    logger.warning(f"[silence] Skipped {preset_id}: no audio_file_path")
                    continue

                # Select thresholds: timbre-specific → fallback to defaults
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
                        f"[silence] Skipped {preset_id} ({timbre}) {wav_path} | "
                        f"mean={mean_db:.1f}dB active={active_ratio:.4f} "
                        f"max_rms={max_rms_db:.1f}dB peak={peak_amp_db:.1f}dB "
                        f"[thr={thr}dB, min_active={min_act}, peak_thr={peak_thr}dB]"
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
