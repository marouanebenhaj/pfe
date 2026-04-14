from pathlib import Path
from src.preprocessing.mel_spec import audio_to_mels_jsonl
from src.utils.logger import get_logger
from config.file_paths import  DATASET_DIR  ,SPECTROGRAMS_DIR

logger = get_logger(__name__)


def run_step7_audio_to_mels(
    in_jsonl: Path = DATASET_DIR / "combined_no_silence.jsonl",
    out_jsonl: Path = DATASET_DIR / "combined_with_specs.jsonl",
    spectrograms_dir: Path = SPECTROGRAMS_DIR,
    sr: int = 44100,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
    fmin: float = 20.0,
    fmax: float | None = None,
    overwrite: bool = False,
):
    spectrograms_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    saved, errors = audio_to_mels_jsonl(
        input_jsonl=in_jsonl,
        output_jsonl=out_jsonl,
        spectrograms_dir=spectrograms_dir,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmin=fmin,
        fmax=fmax,
        overwrite=overwrite,
    )
    logger.info(f"Step7: spectrograms saved={saved}, errors={errors}")
    return saved, errors

if __name__ == "__main__":
    run_step7_audio_to_mels()
