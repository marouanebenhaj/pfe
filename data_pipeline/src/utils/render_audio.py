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
    max_presets: int = 10  # <- limit for testing
):
    """
    Renders audio using the Vital VST3 plugin with a specified preset and MIDI note.
    Only the first `max_presets` presets will be rendered (for testing).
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

    logger.info(f"\n🎼 Processing presets from '{preset_jsonl_file}' for timbre '{timbre_name}' (max {max_presets})")
    rendered_count = 0

    try:
        with open(preset_jsonl_file, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                if rendered_count >= max_presets:
                    logger.info(f"⏹️ Reached limit of {max_presets} presets. Stopping early for testing.")
                    break

                try:
                    preset_params = json.loads(line.strip())

                    selected_midi_note = random.randint(min_midi_note, max_midi_note)
                    vital_plugin_instance.load_preset(VITAL_PRESET_FILE_PATH)

                    for param_name, param_value in preset_params.items():
                        try:
                            setattr(vital_plugin_instance, param_name, param_value)
                        except AttributeError:
                            logger.warning(f"⚠️ Parameter '{param_name}' not found in Vital.")
                        except Exception as set_e:
                            logger.error(f"❌ Error setting parameter '{param_name}' to '{param_value}': {set_e} (Preset {line_num})")

                    midi_messages = [
                        Message("note_on", note=selected_midi_note, velocity=velocity, time=0),
                        Message("note_off", note=selected_midi_note, velocity=0, time=duration_seconds),
                    ]

                    audio = vital_plugin_instance(
                        midi_messages=midi_messages,
                        duration=duration_seconds,
                        sample_rate=sample_rate,
                        num_channels=2,
                        buffer_size=buffer_size,
                    )

                    hash_input = json.dumps(preset_params, sort_keys=True) + str(selected_midi_note)
                    params_hash = hashlib.md5(hash_input.encode("utf-8")).hexdigest()[:8]

                    output_audio_filename = AUDIO_DIR / f"{timbre_name}_note{selected_midi_note}_{params_hash}.wav"
                    # Transpose (channels, frames) -> (frames, channels)
                    sf.write(output_audio_filename, audio.T, sample_rate)

                    combined_entry = preset_params.copy()
                    combined_entry["midi_note"] = selected_midi_note
                    combined_entry["audio_file_path"] = str(output_audio_filename)

                    json.dump(combined_entry, combined_dataset_outfile_handle)
                    combined_dataset_outfile_handle.write("\n")
                    rendered_count += 1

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

    logger.info(f"--- Finished rendering {rendered_count} audio files for {timbre_name} ---")