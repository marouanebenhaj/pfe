from pathlib import Path

# Root of this data_pipeline package (synthInvV3/data_pipeline/)
BASE_DIR = Path(__file__).parent.parent

# All generated data lives under synthInvV3/data_pipeline/data/
DATA_DIR          = BASE_DIR / "data"
DATASET_DIR       = DATA_DIR / "dataset"
SPLITS_DIR        = DATA_DIR / "splits"
SPECTROGRAMS_DIR  = DATA_DIR / "spectrograms"
PARAMETERS_DIR    = DATA_DIR / "parameters"
PARAM_SCALERS_PATH = PARAMETERS_DIR / "param_scalers.json"

# Reuse rendered audio from synthInvV1 — shared with V2, now expanded by step5b
_REPO_ROOT       = BASE_DIR.parents[1]   # SynthInv/
_PFE_DATA        = _REPO_ROOT / "synthInvV1" / "data_pipeline" / "data"
PFE_AUDIO_DIR    = _PFE_DATA / "audio"
PFE_DATASET_DIR  = _PFE_DATA / "dataset"

# Step 6 sources: synthInvV1's combined_dataset.jsonl now contains V2 + V3 multi-MIDI renders.
# We use the raw combined file (not pre-filtered) so step6 re-filters the full expanded set.
# If synthInvV1's silence-filtered file happens to be up-to-date, it can be used as fast path too.
PFE_NO_SILENCE_JSONL = PFE_DATASET_DIR / "combined_no_silence.jsonl"
PFE_COMBINED_JSONL   = PFE_DATASET_DIR / "combined_dataset.jsonl"

# Checkpoints live at synthInvV3/checkpoints/
CHECKPOINTS_DIR = BASE_DIR.parent / "checkpoints"

for _d in [DATA_DIR, DATASET_DIR, SPLITS_DIR, SPECTROGRAMS_DIR, PARAMETERS_DIR, CHECKPOINTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)
