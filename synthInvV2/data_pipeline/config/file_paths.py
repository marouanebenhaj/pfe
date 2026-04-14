from pathlib import Path

# Root of this data_pipeline package
BASE_DIR = Path(__file__).parent.parent

# All generated data lives under synthInvV2/data_pipeline/data/
DATA_DIR          = BASE_DIR / "data"
DATASET_DIR       = DATA_DIR / "dataset"
SPLITS_DIR        = DATA_DIR / "splits"
SPECTROGRAMS_DIR  = DATA_DIR / "spectrograms"
PARAMETERS_DIR    = DATA_DIR / "parameters"
PARAM_SCALERS_PATH = PARAMETERS_DIR / "param_scalers.json"

# Reuse existing rendered audio and dataset from synthInvV1 — no need to re-render
_REPO_ROOT       = BASE_DIR.parents[1]   # SynthInv/
_PFE_DATA        = _REPO_ROOT / "synthInvV1" / "data_pipeline" / "data"
PFE_AUDIO_DIR    = _PFE_DATA / "audio"
PFE_DATASET_DIR  = _PFE_DATA / "dataset"
# Preferred source for step6: synthInvV1's already silence-filtered JSONL
PFE_NO_SILENCE_JSONL = PFE_DATASET_DIR / "combined_no_silence.jsonl"
# Fallback: raw combined dataset (before silence filtering)
PFE_COMBINED_JSONL   = PFE_DATASET_DIR / "combined_dataset.jsonl"

# Checkpoints live at synthInvV2/checkpoints/
CHECKPOINTS_DIR = BASE_DIR.parent / "checkpoints"

for _d in [DATA_DIR, DATASET_DIR, SPLITS_DIR, SPECTROGRAMS_DIR, PARAMETERS_DIR, CHECKPOINTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)
