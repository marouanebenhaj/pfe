import json
from pathlib import Path
import numpy as np
import librosa
from src.utils.logger import get_logger

logger = get_logger(__name__)

def wav_to_mel(
    wav_path: Path,
    sr: int = 44100,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
    fmin: float = 20.0,
    fmax: float | None = None,   # None → sr/2
    power: float = 2.0,          # power spectrogram for mel
    to_db: bool = True,
):
    """
    Load audio, compute Mel spectrogram.
    Returns (mel: np.ndarray) — float32
    """
    y, sr_loaded = librosa.load(str(wav_path), sr=sr, mono=True)  # resample & mono
    S = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmin=fmin,
        fmax=fmax,
        power=power,
    )
    if to_db:
        S = librosa.power_to_db(S, ref=np.max)
    return S.astype(np.float32)

def audio_to_mels_jsonl(
    input_jsonl: Path,
    output_jsonl: Path,
    spectrograms_dir: Path,
    sr: int = 44100,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
    fmin: float = 20.0,
    fmax: float | None = None,
    overwrite: bool = False,
):
    """
    Read rows from input_jsonl (expects 'audio_file_path'), write:
      - .npy mel files to spectrograms_dir
      - new JSONL to output_jsonl with 'spectrogram_path' field added
    """
    spectrograms_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    errors = 0

    logger.info(
        f"[mels] Start | in={input_jsonl} out={output_jsonl} specs_dir={spectrograms_dir} "
        f"sr={sr} n_mels={n_mels} n_fft={n_fft} hop={hop_length}"
    )

    with input_jsonl.open("r", encoding="utf-8") as fin, output_jsonl.open("w", encoding="utf-8") as fout:
        for i, line in enumerate(fin, 1):
            try:
                row = json.loads(line)
                wav_path = Path(row["audio_file_path"])
                preset_id = row.get("preset_id", f"row{i}")

                # Generate a deterministic filename (preset_id + midi_note if available)
                stem = f"{preset_id}"
                if "midi_note" in row:
                    stem += f"_note{row['midi_note']}"
                spec_path = spectrograms_dir / f"{stem}.npy"

                if spec_path.exists() and not overwrite:
                    row["spectrogram_path"] = str(spec_path)
                    fout.write(json.dumps(row) + "\n")
                    kept += 1
                    if i % 200 == 0:
                        logger.info(f"[mels] processed={i} saved={kept} errors={errors}")
                    continue

                mel = wav_to_mel(
                    wav_path,
                    sr=sr,
                    n_mels=n_mels,
                    n_fft=n_fft,
                    hop_length=hop_length,
                    fmin=fmin,
                    fmax=fmax,
                )
                np.save(spec_path, mel)

                row["spectrogram_path"] = str(spec_path)
                fout.write(json.dumps(row) + "\n")
                kept += 1

                if i % 200 == 0:
                    logger.info(f"[mels] processed={i} saved={kept} errors={errors}")

            except Exception as e:
                errors += 1
                logger.error(f"[mels] line {i} failed: {e}")

    logger.info(f"[mels] DONE saved={kept} errors={errors} → {output_jsonl}")
    return kept, errors
