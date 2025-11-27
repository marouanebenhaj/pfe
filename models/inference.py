from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import math # <--- ADDED THIS IMPORT

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import librosa
import hashlib
import re
from pedalboard import load_plugin
from mido import Message
import soundfile as sf
import traceback
import logging

# Set up a logger for a better output
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# --- Your modules (assuming these are in the same directory structure) ---
# NOTE: These imports assume the file structure from the previous sessions
from models.models import build_model, get_param_order
from data_pipeline.config.file_paths import (
    BASE_DIR,
    NORMALIZATION_DIR,
    AUDIO_DIR,
    DISCRETE_VALUES_DIR,
    DISCRETE_VALUES_TEMPLATE
)
from data_pipeline.config.vital_config import (
    VITAL_PRESET_FILE_PATH,
    VITAL_VST3_PLUGIN_PATH,
    MIDI_INFO
)
from data_pipeline.src.utils.logger import get_logger

# Constants
EPS = 1e-6 # numeric stability for division
EPS_TIME = 1e-4 # avoid log10(0) for time-like params
# Corrected the padding length to match the model's expected width (224).
# The error message suggests the model was trained to expect a width of 224, not 1024.
AST_PAD_LENGTH = 224 
AST_TARGET_MEL_HEIGHT = 224 # The specific height the AST model expects

# Define paths to necessary files
CHECKPOINTS_DIR = Path(BASE_DIR) / "checkpoints"
NORM_STATS_PATH = NORMALIZATION_DIR / "spectrogram_stats.npz"
PARAM_SCALERS_PATH = NORMALIZATION_DIR / "param_scalers.json"

# New path for the output directory as requested by the user
OUTPUT_BASE_DIR = Path("C:/Users/Khalil/Desktop/PFEMARWEN/spec/TEST_WAV")
INFERENCE_JSONL_PATH = OUTPUT_BASE_DIR / "wav_info.jsonl"
STUDY_PARAMS_PATH = Path("data_pipeline/data/parameters/study_parameters.json")


# --- Re-implementations of preprocessing/normalization functions for a standalone script ---
def wav_to_mel(
    wav_path: Path,
    sr: int = 44100,
    n_mels: int = 128, # Keeping the original 128 as requested
    n_fft: int = 2048,
    hop_length: int = 512,
    fmin: float = 20.0,
    fmax: float | None = None,
    power: float = 2.0,
    to_db: bool = True,
):
    """
    Load audio, compute Mel spectrogram.
    Returns (mel: np.ndarray) — float32
    """
    try:
        y, sr_loaded = librosa.load(str(wav_path), sr=sr, mono=True)  # resample & mono
    except Exception as e:
        raise RuntimeError(f"Error loading audio file {wav_path}: {e}")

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

def zscore_normalize_spectrogram(spec: np.ndarray, mel_mean: np.ndarray, mel_std: np.ndarray, eps: float = EPS) -> np.ndarray:
    return ((spec - mel_mean[:, None]) / (mel_std[:, None] + eps)).astype(np.float32)

def resize_spectrogram_height(spec_tensor: torch.Tensor, target_height: int) -> torch.Tensor:
    """
    Resizes the height (frequency axis) of a spectrogram tensor.
    
    Args:
        spec_tensor: The input tensor of shape (batch, channels, height, width).
        target_height: The desired height of the output tensor.
    
    Returns:
        The resized tensor.
    """
    # Use 'bilinear' interpolation for spectrograms
    return F.interpolate(spec_tensor, size=(target_height, spec_tensor.shape[3]), mode='bilinear', align_corners=False)


def pad_spectrogram(spec: np.ndarray, pad_length: int) -> np.ndarray:
    """Pads or truncates the spectrogram along the time axis to a fixed length."""
    current_length = spec.shape[1]
    
    if current_length > pad_length:
        # Truncate if the spectrogram is too long
        padded_spec = spec[:, :pad_length]
    elif current_length < pad_length:
        # Pad with the mean value if it's too short
        mean_val = np.mean(spec)
        padding = np.full((spec.shape[0], pad_length - current_length), mean_val, dtype=spec.dtype)
        padded_spec = np.concatenate((spec, padding), axis=1)
    else:
        # No padding needed
        padded_spec = spec
    
    return padded_spec

def normalize_pitch(midi: float | int, pitch_cfg: Dict[str, Any]) -> float:
    pmin, pmax = float(pitch_cfg["min"]), float(pitch_cfg["max"])
    return float(np.clip((float(midi) - pmin) / (pmax - pmin), 0.0, 1.0))

def _denorm_linear(xhat: float, xmin: float, xmax: float) -> float:
    return float(xmin + xhat * (xmax - xmin))

def _denorm_log10(xhat: float, xmin: float, xmax: float) -> float:
    xmin_eff = max(xmin, EPS_TIME)
    xmax_eff = max(xmax, EPS_TIME)
    zmin = math.log10(xmin_eff)
    zmax = math.log10(xmax_eff)
    z = zmin + xhat * (zmax - zmin)
    return float(10 ** z)

def denormalize_param(name: str, xhat: float, params_cfg: Dict[str, Any]) -> float:
    if name not in params_cfg:
        raise KeyError(f"Parameter not in NORMALIZATION_CONFIG: {name}")
    cfg = params_cfg[name]
    xmin, xmax = float(cfg["min"]), float(cfg["max"])
    scale = cfg.get("scale", "linear").lower()
    if scale == "linear":
        return _denorm_linear(float(xhat), xmin, xmax)
    elif scale == "log10":
        return _denorm_log10(float(xhat), xmin, xmax)
    else:
        raise ValueError(f"Unknown scale '{scale}' for parameter '{name}'")

def load_discrete_values(param_name):
    """Load discrete values for a parameter from its JSON file."""
    discrete_file = DISCRETE_VALUES_DIR / f"{param_name}_values.json"
    try:
        with open(discrete_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get("values", [])
    except FileNotFoundError:
        logger.warning(f"Discrete values file not found for '{param_name}': {discrete_file}")
        return []
    except Exception as e:
        logger.error(f"Error loading discrete values for '{param_name}': {e}")
        return []

def find_closest_discrete_value(target_value, discrete_values):
    """
    Find the closest discrete value to the target value from a list of strings
    that may contain units.
    """
    if not discrete_values:
        return target_value
    
    def extract_float(val):
        """Extract the numeric part from a string, including scientific notation."""
        match = re.search(r"-?\d+\.?\d*(e-?\d+)?", str(val))
        if match:
            return float(match.group())
        else:
            raise ValueError(f"Cannot convert '{val}' to float")

    try:
        discrete_floats = [extract_float(val) for val in discrete_values]
        target_float = extract_float(target_value)

        closest_value = min(discrete_floats, key=lambda x: abs(x - target_float))
        closest_index = discrete_floats.index(closest_value)

        return discrete_values[closest_index]

    except (ValueError, TypeError) as e:
        logger.warning(f"Error finding closest discrete value for {target_value}: {e}. Returning original value.")
        return target_value

def process_inferred_params(inferred_params, study_params):
    """
    Processes denormalized parameters, handling discrete values and adding units.
    """
    processed_params = {}
    
    # Mapping for units
    units_map = {
        'envelope_1_attack': ' secs',
        'envelope_1_decay': ' secs',
        'filter_1_cutoff': ' semitones',
        'filter_2_cutoff': ' semitones',
        'lfo_1_frequency': ' secs',
        'oscillator_1_unison_voices': 'v', 
    }

    for param_name, raw_value in inferred_params.items():
        param_config = study_params.get(param_name)
        if not param_config:
            logger.warning(f"Parameter '{param_name}' not found in study_parameters. Skipping.")
            continue

        final_value = raw_value

        if param_config.get('discrete', False):
            discrete_values = load_discrete_values(param_name)
            final_value = find_closest_discrete_value(raw_value, discrete_values)
            logger.info(f"Param '{param_name}' (discrete): raw={raw_value:.3f} -> final={final_value}")
        else:
            unit = units_map.get(param_name)
            if unit:
                if unit == 'v':
                    final_value = f"{final_value:.0f}{unit}"
                else:
                    final_value = f"{final_value}{unit}"
            logger.info(f"Param '{param_name}' (continuous): raw={raw_value:.3f} -> final={final_value}")
        
        processed_params[param_name] = final_value
    
    return processed_params

def synthesize_audio_from_params(processed_params, midi_note, audio_dir):
    """
    Synthesizes a new audio file from a set of processed Vital parameters.
    """
    vital_plugin_instance = None
    try:
        vital_plugin_instance = load_plugin(VITAL_VST3_PLUGIN_PATH)
        logger.info("✅ Vital plugin loaded successfully.")
    except Exception as e:
        logger.error(f"❌ Error loading Vital plugin: {e}")
        return

    try:
        vital_plugin_instance.load_preset(VITAL_PRESET_FILE_PATH)
        logger.info(f"✅ Preset loaded from {VITAL_PRESET_FILE_PATH}.")
    except Exception as e:
        logger.error(f"❌ Error loading preset: {e}")
        if vital_plugin_instance:
            del vital_plugin_instance
        return

    # Apply the inferred parameters to the plugin
    for param_name, param_value in processed_params.items():
        try:                                           
            if param_name == "oscillator_2_transpose" and isinstance(param_value, str):
                try:
                    param_value = int(param_value)
                except ValueError:
                     logger.error(f"❌ Could not convert oscillator_2_transpose value '{param_value}' to int. Skipping parameter.")
                     continue
            setattr(vital_plugin_instance, param_name, param_value)
        except AttributeError:
            logger.warning(f"⚠️ Parameter '{param_name}' not found in Vital.")
        except Exception as set_e:
            logger.error(f"❌ Error setting parameter '{param_name}' to '{param_value}': {set_e}")
            
    # Generate MIDI messages for rendering
    midi_messages = [
        Message("note_on", note=midi_note, velocity=MIDI_INFO['VELOCITY'], time=0),
        Message("note_off", note=midi_note, velocity=0, time=MIDI_INFO['DURATION_SECONDS']),
    ]

    # Render the audio
    audio = vital_plugin_instance(
        midi_messages=midi_messages,
        duration=MIDI_INFO['DURATION_SECONDS'],
        sample_rate=MIDI_INFO['SAMPLE_RATE'],
        num_channels=2,
        buffer_size=MIDI_INFO['BUFFER_SIZE'],
    )

    # Generate a unique filename and save the audio
    hash_input = json.dumps(processed_params, sort_keys=True) + str(midi_note)
    params_hash = hashlib.md5(hash_input.encode("utf-8")).hexdigest()[:8]
    output_audio_filename = audio_dir / f"inferred_audio_note{midi_note}_{params_hash}.wav"
    sf.write(output_audio_filename, audio.T, MIDI_INFO['SAMPLE_RATE'])
    
    logger.info(f"✅ Synthesized audio saved to: {output_audio_filename}")

    if vital_plugin_instance:
        del vital_plugin_instance
        logger.info(f"🔌 Plugin instance unloaded.")


# --- Main Inference Function ---
def infer_and_denormalize(model_name: str):
    """
    Loads a sound, performs inference with the trained model, and denormalizes the parameters.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Create the new inferred audio directory based on the model name
    inferred_audio_dir = OUTPUT_BASE_DIR / f"BEST_{model_name}_inferred_audio"
    inferred_audio_dir.mkdir(parents=True, exist_ok=True)
    print(f"✅ Created output directory: {inferred_audio_dir}")
    
    # Load normalization stats and config
    print("Loading normalization stats and config...")
    norm_stats = np.load(NORM_STATS_PATH, allow_pickle=True)
    mel_mean = norm_stats["mel_mean"]
    mel_std = norm_stats["mel_std"]
    
    with open(PARAM_SCALERS_PATH, "r") as f:
        normalization_config = json.load(f)

    # Load study parameters for post-processing
    try:
        with open(STUDY_PARAMS_PATH, "r", encoding="utf-8") as f:
            study_params = json.load(f)
        print("✅ Study parameters loaded.")
    except Exception as e:
        print(f"❌ Error loading study parameters: {e}")
        return

    # Load model from checkpoint
    checkpoint_path = CHECKPOINTS_DIR / f"best_{model_name}.pt"
    if not checkpoint_path.exists():
        print(f"Error: Model checkpoint not found at {checkpoint_path}. Please train a model with name '{model_name}' first.")
        return

    print(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model(name=model_name)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    # Load all audio file rows from the JSONL file
    try:
        with open(INFERENCE_JSONL_PATH, "r") as f:
            rows = [json.loads(line) for line in f]
    except Exception as e:
        print(f"Error loading inference JSONL file: {e}")
        return

    # Loop through each line in the JSONL file and perform inference
    for i, audio_info in enumerate(rows):
        audio_file_path = Path(audio_info["audio_file_path"])
        if not audio_file_path.exists():
            print(f"Error: Audio file not found at {audio_file_path}. Skipping.")
            continue

        # 1. Preprocess the audio
        print(f"\nProcessing audio file {i+1}/{len(rows)}: {audio_file_path}")
        print(f"   - Sound Name: {audio_info.get('name', 'N/A')}")
        print(f"   - MIDI Note: {audio_info.get('midi_note', 'N/A')}")
        
        mel_spectrogram = wav_to_mel(audio_file_path)

        # 2. Normalize the spectrogram and pitch
        normalized_mel = zscore_normalize_spectrogram(mel_spectrogram, mel_mean, mel_std)

        # 3. Convert to tensor and add batch/channel dimensions
        normalized_mel_tensor = torch.from_numpy(normalized_mel).unsqueeze(0).unsqueeze(0).to(device)

        # 4. Handle AST/ConvNeXt-specific padding and resizing
        # This is where we ensure consistency between training and inference
        if "ast" in model_name.lower() or "convnext" in model_name.lower():
            # First, resize the height (frequency axis) to match the model's expectation
            print(f"Resizing spectrogram height from {normalized_mel_tensor.shape[2]} to {AST_TARGET_MEL_HEIGHT}...")
            normalized_mel_tensor = resize_spectrogram_height(normalized_mel_tensor, AST_TARGET_MEL_HEIGHT)
            
            # Then, pad the time axis to the target length
            print(f"Padding spectrogram for model to length {AST_PAD_LENGTH}...")
            normalized_mel_np = normalized_mel_tensor.squeeze(0).squeeze(0).cpu().numpy()
            normalized_mel_np = pad_spectrogram(normalized_mel_np, AST_PAD_LENGTH)
            normalized_mel_tensor = torch.from_numpy(normalized_mel_np).unsqueeze(0).unsqueeze(0).to(device)


        pitch = audio_info["midi_note"]
        normalized_pitch = normalize_pitch(pitch, normalization_config["pitch"])
        normalized_pitch_tensor = torch.tensor([[normalized_pitch]], dtype=torch.float32).to(device)
        
        # 5. Perform inference
        print("Performing model inference...")
        with torch.no_grad():
            inferred_params_normalized = model(normalized_mel_tensor, normalized_pitch_tensor)
        
        # 6. Denormalize the inferred parameters
        inferred_params_normalized_list = inferred_params_normalized.cpu().squeeze().tolist()
        param_order = get_param_order()
        
        inferred_params_denormalized = {}
        for idx, param_name in enumerate(param_order):
            denorm_value = denormalize_param(param_name, inferred_params_normalized_list[idx], normalization_config["parameters"])
            inferred_params_denormalized[param_name] = denorm_value

        # 7. Log the results
        print("-" * 30)
        print("Inferred Denormalized Parameters")
        print("-" * 30)
        for param, value in inferred_params_denormalized.items():
            print(f"   {param}: {value:.4f}")
        print("-" * 30)
        
        # 8. Process and synthesize audio
        print("Processing and synthesizing audio...")
        processed_params = process_inferred_params(inferred_params_denormalized, study_params)
        synthesize_audio_from_params(processed_params, pitch, inferred_audio_dir)

    print("\nInference and synthesis completed for all files.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference with a specified model.")
    parser.add_argument(
        '--model_name', 
        type=str, 
        required=True,
        help="The name of the model to use for inference (e.g., 'baseline-small' or 'ast')."
    )
    args = parser.parse_args()
    
    infer_and_denormalize(args.model_name)
