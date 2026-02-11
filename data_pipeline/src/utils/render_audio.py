import json
import hashlib
import random
from pedalboard import load_plugin
from mido import Message
import soundfile as sf
from config.vital_config import VITAL_PRESET_FILE_PATH, VITAL_VST3_PLUGIN_PATH, MIDI_INFO
from config.file_paths import AUDIO_DIR 
import traceback
from src.utils.logger import get_logger

logger = get_logger(__name__)

sample_rate = MIDI_INFO["SAMPLE_RATE"]
duration_seconds = MIDI_INFO["DURATION_SECONDS"]
velocity = MIDI_INFO["VELOCITY"]
buffer_size = MIDI_INFO["BUFFER_SIZE"]

def render_audio(
    preset_jsonl_file: str,
    timbre_name: str,
    min_midi_note: int,
    max_midi_note: int,
    combined_dataset_outfile_handle,
    max_presets: int = 20000, # Use 20000 for production, or a lower number for quick testing
    presets_to_skip: set = None  # Argument to hold unique IDs of processed presets
):
    """
    Renders audio using the Vital VST3 plugin with a specified preset and MIDI note.
    Skips presets whose unique ID (hash of params + midi note) are in presets_to_skip.
    """
    if presets_to_skip is None:
        presets_to_skip = set()
    
    # LOG: Initial skip count
    logger.info(f"Timbre {timbre_name}: Starting with {len(presets_to_skip)} unique hashes to skip.")
    
    vital_plugin_instance = None
    try:
        vital_plugin_instance = load_plugin(VITAL_VST3_PLUGIN_PATH)
        logger.info("✅ Vital plugin loaded successfully.")
    except Exception as e:
        logger.error(f"❌ Error loading Vital plugin: {e}")
        return

    try:
        # Load the base preset once
        vital_plugin_instance.load_preset(VITAL_PRESET_FILE_PATH)
        logger.info(f"✅ Base preset loaded from {VITAL_PRESET_FILE_PATH}.")
    except Exception as e:
        logger.error(f"❌ Error loading preset: {e}")
        if vital_plugin_instance:
            del vital_plugin_instance
        return

    logger.info(f"\n🎼 Processing presets from '{preset_jsonl_file}' for timbre '{timbre_name}' (max {max_presets})")
    rendered_count = 0
    skipped_count = 0

    try:
        with open(preset_jsonl_file, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                # Check against the total processed count (rendered + skipped)
                if rendered_count + skipped_count >= max_presets:
                    logger.info(f"⏹️ Reached limit of {max_presets} total lines (rendered or skipped). Stopping early.")
                    break

                try:
                    preset_params = json.loads(line.strip())

                    # 1. Select the random MIDI note
                    selected_midi_note = random.randint(min_midi_note, max_midi_note)
                    
                    # 2. Calculate the unique ID (hash of sorted params + random note)
                    hash_input = json.dumps(preset_params, sort_keys=True) + str(selected_midi_note)
                    params_hash = hashlib.md5(hash_input.encode("utf-8")).hexdigest()[:8]
                    
                    # 3. CHECKPOINT LOGIC: Skip if this specific render already exists
                    if params_hash in presets_to_skip:
                        skipped_count += 1
                        continue 

                    # 4. If not skipped, proceed with rendering:
                    vital_plugin_instance.load_preset(VITAL_PRESET_FILE_PATH)

                    for param_name, param_value in preset_params.items():
                        try:
                            # Convert oscillator_2_transpose to numeric if it's a string
                            if param_name == "oscillator_2_transpose" and isinstance(param_value, str):
                                try:
                                    param_value = float(param_value)
                                except ValueError:
                                    logger.error(f"❌ Could not convert oscillator_2_transpose value '{param_value}' to int. Skipping parameter.")
                                    continue
                            setattr(vital_plugin_instance, param_name, param_value)
                        except AttributeError:
                            logger.warning(f"⚠️ Parameter '{param_name}' not found in Vital.")
                        except Exception as set_e:
                            logger.error(f"❌ Error setting parameter '{param_name}' to '{param_value}': {set_e} (Preset {line_num})")

                    midi_messages = [
                        Message("note_on", note=selected_midi_note, velocity=velocity, time=0),
                        Message("note_off", note=selected_midi_note, velocity=0, time=duration_seconds),
                    ]

                    # Perform VST Rendering
                    audio = vital_plugin_instance(
                        midi_messages=midi_messages,
                        duration=duration_seconds,
                        sample_rate=sample_rate,
                        num_channels=2,
                        buffer_size=buffer_size,
                    )

                    # Save Audio File
                    output_audio_filename = AUDIO_DIR / f"{timbre_name}_note{selected_midi_note}_{params_hash}.wav"
                    sf.write(output_audio_filename, audio.T, sample_rate)

                    # Save Dataset Entry (CRUCIAL: Includes the hash for checkpointing)
                    combined_entry = preset_params.copy()
                    combined_entry["timbre_name"] = timbre_name       # For dataset context
                    combined_entry["preset_id"] = params_hash         # The hash used for skipping/checking
                    combined_entry["midi_note"] = selected_midi_note
                    combined_entry["audio_file_path"] = str(output_audio_filename)

                    json.dump(combined_entry, combined_dataset_outfile_handle)
                    combined_dataset_outfile_handle.write("\n")
                    combined_dataset_outfile_handle.flush() # Ensure it's written immediately to disk
                    rendered_count += 1
                    
                    # LOG: Running progress update
                    if (rendered_count + skipped_count) % 1000 == 0:
                         logger.info(f"Progress for {timbre_name}: Processed {rendered_count + skipped_count} total lines ({rendered_count} rendered, {skipped_count} skipped).")

                except json.JSONDecodeError as jd_e:
                    logger.error(f"❌ Error parsing JSON on line {line_num}: {jd_e}. Skipping line.")
                except Exception as render_e:
                    logger.error(f"❌ Error rendering preset on line {line_num}: {render_e}")
                    traceback.print_exc()

    except FileNotFoundError:
        logger.error(f"❌ Presets file not found: {preset_jsonl_file}")
    except Exception as e:
        logger.error(f"❌ Unexpected error reading '{preset_jsonl_file}': {e}")
        traceback.print_exc()
    finally:
        if vital_plugin_instance:
            del vital_plugin_instance
            logger.info(f"🔌 Plugin instance for {timbre_name} unloaded.")

    # LOG: Final summary
    logger.info(f"--- Finished rendering {rendered_count} audio files for {timbre_name} ({skipped_count} skipped) ---")
