from src.utils.render_audio import render_audio
from src.utils.logger import get_logger
from config.file_paths import PRESETS_DIR, AUDIO_DIR,DATASET_DIR
import os
import json 
import sys 

logger = get_logger(__name__)

# --- Define configurations for each timbre (JSONL file, output subfolder, MIDI range) ---
timbre_configs = {
    "bass": {
        "jsonl_file": "bass_presets.jsonl",
        "min_midi": 12,  # C0: Deep Sub/Rumble
        "max_midi": 48   # C3: Upper limit for Bass lines/Fills
    },
    "lead": {
        "jsonl_file": "lead_presets.jsonl",
        "min_midi": 48,  # C3: Standard Lead territory
        "max_midi": 84   # C6: High Screaming Solos
    },
    "pad": {
        "jsonl_file": "pad_presets.jsonl",
        "min_midi": 36,  # C2: Low enough for body, but avoids chord muddiness
        "max_midi": 72   # C5: High enough for "Air" and "Shimmer"
    },
    "percs": {
        "jsonl_file": "percs_presets.jsonl",
        "min_midi": 24,  # C1: Low for Kicks/Toms
        "max_midi": 84   # C6: High for Hats/Snares/Cymbals
    },
    "random": {
        "jsonl_file": "random_presets.jsonl",
        "min_midi": 12,  # Full musical range
        "max_midi": 84   # Capped at C6 to avoid painful ultrasonic frequencies
    }
}

def get_processed_presets(combined_dataset_file):
    """
    Reads the combined dataset file and returns a set of unique preset identifiers (hashes) 
    that have already been processed and saved.
    """
    processed_hashes = set()
    if not os.path.exists(combined_dataset_file):
        logger.warning(f"Combined dataset file not found: {combined_dataset_file}. Starting fresh.")
        return processed_hashes
        
    logger.info(f"Checking existing dataset file for processed presets: {combined_dataset_file}")
    
    try:
        with open(combined_dataset_file, 'r', encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    # We rely on the 'preset_id' key (which holds the hash) added 
                    # by the updated render_audio function.
                    preset_id = data.get('preset_id') 
                    if preset_id:
                        processed_hashes.add(preset_id)
                except json.JSONDecodeError:
                    logger.error(f"Skipping badly formatted JSON line in dataset file.")
        
        logger.info(f"Found {len(processed_hashes)} already processed unique presets in the dataset.")
    except Exception as e:
        logger.error(f"Error reading dataset file, proceeding with empty set: {e}")
        processed_hashes = set()

    return processed_hashes


def run_step5():
    # Ensure directories exist
    os.makedirs(AUDIO_DIR, exist_ok=True)
    os.makedirs(DATASET_DIR, exist_ok=True)
    combined_dataset_file = os.path.join(DATASET_DIR, "combined_dataset.jsonl")

    # 1. Load the checkpoint set of already processed presets
    processed_hashes = get_processed_presets(combined_dataset_file)
    
    # 2. Open the combined file in APPEND mode ('a') to safely continue writing
    try:
        with open(combined_dataset_file, "a", encoding="utf-8") as combined_f:
            for timbre_name, config in timbre_configs.items():
                logger.info(f"\n=== Starting audio rendering for timbre: {timbre_name.upper()} ===")
                
                # Pass the entire set of processed hashes to the rendering function.
                render_audio(
                    preset_jsonl_file=PRESETS_DIR / config["jsonl_file"],
                    timbre_name=timbre_name,
                    min_midi_note=config["min_midi"],
                    max_midi_note=config["max_midi"],
                    combined_dataset_outfile_handle=combined_f,
                    max_presets=20000, # Use the maximum limit for full runs
                    presets_to_skip=processed_hashes # NEW ARGUMENT
                )
                
                logger.info(f"=== Completed audio rendering for timbre: {timbre_name.upper()} ===\n")
                
        logger.info(f"All audio rendering completed. Combined dataset saved to {combined_dataset_file}")
        return True
    except Exception as e:
        logger.error(f"Critical error during file writing or processing loop: {e}")
        return False


if __name__ == "__main__":
    if run_step5():
        logger.info("Step5 completed: all audio files are generated.")
    else:
        logger.error("Step5 failed!")
