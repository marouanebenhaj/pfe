import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
PARAMETERS_DIR = DATA_DIR / "parameters"
DISCRETE_VALUES_DIR = PARAMETERS_DIR / "discrete_values"
TIMBRE_RANGES_DIR = PARAMETERS_DIR / "timbre_ranges"
PRESETS_DIR = DATA_DIR / "presets"
AUDIO_DIR = DATA_DIR / "audio"
SPECTROGRAMS_DIR = DATA_DIR / "spectrograms"
#VANILLA_SPECTORGRAMS_DIR= SPECTROGRAMS_DIR/"vanilla_spectorgrams"
NORM_SPECTROGRAMS_DIR = SPECTROGRAMS_DIR / "norm_spectrograms"
DATASET_DIR = DATA_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
TEST_EVAL_DIR = DATASET_DIR / "test_eval"
NORMALIZATION_DIR = DATA_DIR / "normalization"
NORM_STATS_PATH = NORMALIZATION_DIR / "spectrogram_stats.npz"
PARAM_SCALERS_PATH = NORMALIZATION_DIR / "param_scalers.json"

# Parameter JSON files
VITAL_ALL_PARAMETERS = PARAMETERS_DIR / "vital_all_parameters.json"
STUDY_PARAMETERS = PARAMETERS_DIR / "study_parameters.json"

# Discrete value files template
DISCRETE_VALUES_TEMPLATE = DISCRETE_VALUES_DIR / "{param_name}_values.json"

# Timbre files template  
TIMBRE_PARAMS_TEMPLATE = TIMBRE_RANGES_DIR / "{timbre}_params.json"

# Ensure directories exist
for dir_path in [PARAMETERS_DIR, DISCRETE_VALUES_DIR, TIMBRE_RANGES_DIR, PRESETS_DIR, AUDIO_DIR,DATASET_DIR,SPECTROGRAMS_DIR,NORM_SPECTROGRAMS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)