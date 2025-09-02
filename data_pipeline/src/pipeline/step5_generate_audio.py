from src.utils.render_audio import render_audio
from src.utils.logger import get_logger
from config.file_paths import PRESETS_DIR, AUDIO_DIR,DATASET_DIR
import os
logger = get_logger(__name__)


# --- Define configurations for each timbre (JSONL file, output subfolder, MIDI range) ---
    # MIDI ranges based on our previous discussion:
    # Bass: C0-C2 (MIDI 12-36)
    # Pads: C2-C4 (MIDI 36-60)
    # Percs: C1-C5 (MIDI 24-72)
    # Leads: C3-C6 (MIDI 48-84)
    # Random: C0-C6 (MIDI 12-84)
timbre_configs = {
        "bass": {
            "jsonl_file": "bass_presets.jsonl",
            "min_midi": 12, "max_midi": 36
        },
        "lead": {
            "jsonl_file": "lead_presets.jsonl",
            "min_midi": 48, "max_midi": 84
        },
        "pad": {
            "jsonl_file": "pad_presets.jsonl",
            "min_midi": 36, "max_midi": 60
        },
        "percs": {
            "jsonl_file": "percs_presets.jsonl",
            "min_midi": 24, "max_midi": 72
        },
        "random": {
            "jsonl_file": "random_presets.jsonl",
            "min_midi": 12, "max_midi": 84
        }
    }
def run_step5():
    os.makedirs(AUDIO_DIR, exist_ok=True)
    os.makedirs(DATASET_DIR, exist_ok=True)
    combined_dataset_file = os.path.join(DATASET_DIR, "combined_dataset.jsonl")
    with open(combined_dataset_file, "w", encoding="utf-8") as combined_f:
        for timbre_name, config in timbre_configs.items():
            logger.info(f"\n=== Starting audio rendering for timbre: {timbre_name.upper()} ===")
            render_audio(
                preset_jsonl_file=PRESETS_DIR / config["jsonl_file"],
                timbre_name=timbre_name,
                min_midi_note=config["min_midi"],
                max_midi_note=config["max_midi"],
                combined_dataset_outfile_handle=combined_f
            )
            logger.info(f"=== Completed audio rendering for timbre: {timbre_name.upper()} ===\n")
    logger.info(f"All audio rendering completed. Combined dataset saved to {combined_dataset_file}")
if __name__ == "__main__":
    success = run_step5()
    if success:
        logger.info("Step5 completed: all audio files are generated.")
    else:
        logger.error("Step5 failed!")