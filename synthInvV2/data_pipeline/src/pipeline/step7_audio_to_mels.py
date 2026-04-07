from pathlib import Path
from src.preprocessing.mel_spec import audio_to_multiscale_jsonl
from src.utils.logger import get_logger
from config.file_paths import DATASET_DIR, SPECTROGRAMS_DIR, PFE_AUDIO_DIR

logger = get_logger(__name__)


def run_step7_multiscale_preprocessing(overwrite: bool = False) -> bool:
    """
    Step 7: Multi-scale mel spectrogram extraction.

    Reads:  data/dataset/combined_no_silence.jsonl
    Writes: data/dataset/combined_with_specs.jsonl
            data/spectrograms/multiscale/{stem}_{fine|mid|coarse}.npy
            data/spectrograms/harmonic_vectors/{stem}_harm.npy

    Each JSONL row gains:
      spec_fine_path, spec_mid_path, spec_coarse_path,
      harmonic_vec_path, spectrogram_path (= mid for legacy),
      spectral_centroid, spectral_flatness, norm_rolloff,
      avg_contrast, avg_zcr, avg_rms, attack_time
    """
    in_jsonl  = DATASET_DIR / "combined_no_silence.jsonl"
    out_jsonl = DATASET_DIR / "combined_with_specs.jsonl"

    specs_dir = SPECTROGRAMS_DIR / "multiscale"
    harms_dir = SPECTROGRAMS_DIR / "harmonic_vectors"

    if not in_jsonl.exists():
        logger.error(f"Input not found: {in_jsonl}")
        return False

    logger.info("--- Step 7: Multi-scale Mel + Harmonic Extraction ---")
    logger.info(f"Audio source: {PFE_AUDIO_DIR}")
    logger.info(f"Specs output: {specs_dir}")

    saved, errors = audio_to_multiscale_jsonl(
        input_jsonl=in_jsonl,
        output_jsonl=out_jsonl,
        spectrograms_dir=specs_dir,
        harmonic_dir=harms_dir,
        audio_dir=PFE_AUDIO_DIR,
        overwrite=overwrite,
    )

    logger.info(f"Step 7 complete — saved={saved}, errors={errors}")
    return saved > 0


if __name__ == "__main__":
    run_step7_multiscale_preprocessing()
