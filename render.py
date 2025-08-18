import random 
from pedalboard import load_plugin
from mido import Message
import numpy as np
import soundfile as sf
import os
import json
import hashlib # For creating a unique hash for filenames
import traceback # For detailed error tracing
from pathlib import Path # <--- ADDED THIS IMPORT

# --- Configuration for general audio rendering (constants) ---
SAMPLE_RATE = 44100 # Standard audio sample rate
DURATION_SECONDS = 4 # How long each note will play (including release)
VELOCITY = 100 # MIDI velocity (0-127)
BUFFER_SIZE = 512 # Audio buffer size for rendering

def render_vital_audio(
    vital_vst3_plugin_path: str,
    vital_base_preset_path: str, # Renamed from vital_preset_file_path for clarity
    timbre_name: str, # e.g., "bass", "pad", "random"
    preset_jsonl_file: str, # Path to the JSONL file for this specific timbre
    output_audio_base_folder: str, # The root folder for all generated WAVs (e.g., "data/generated_wavs")
    combined_dataset_outfile_handle, # An open file handle to write to the single combined dataset.jsonl
    min_midi_note: int,
    max_midi_note: int
):
    """
    Renders audio from Vital synth presets for a specific timbre,
    applies random MIDI notes, saves audio, and logs data to a combined JSONL file.

    Args:
        vital_vst3_plugin_path (str): Full path to the Vital VST3 PLUGIN FILE (e.g., Vital.vst3).
        vital_base_preset_path (str): Full path to the BASE Vital .vstpreset file.
                                      This preset will be loaded first to ensure a consistent
                                      starting point before applying random parameters.
        timbre_name (str): The name of the current timbre (e.g., "bass", "lead", "random").
        preset_jsonl_file (str): Path to the JSONL file containing presets for this timbre.
        output_audio_base_folder (str): The root directory where timbre-specific audio folders will be created.
                                        (e.g., "data/generated_wavs").
        combined_dataset_outfile_handle: An open file handle (in 'w' or 'a' mode) for the
                                         single combined dataset.jsonl file.
        min_midi_note (int): Minimum MIDI note number for random selection (inclusive).
        max_midi_note (int): Maximum MIDI note number for random selection (inclusive).
    """

    # --- Construct timbre-specific output folder ---
    # e.g., "data/generated_wavs/bass_sounds"
    output_folder = os.path.join(output_audio_base_folder, f"{timbre_name}_sounds")
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created timbre-specific output folder: {output_folder}")

    # --- Load the Vital VST3 Plugin ---
    vital_plugin_instance = None
    try:
        vital_plugin_instance = load_plugin(vital_vst3_plugin_path)
        print(f"Successfully loaded Vital VST3 plugin for {timbre_name}.")
    except Exception as e:
        print(f"❌ Error loading Vital VST3 PLUGIN for {timbre_name}. Make sure the path is correct and Vital is installed: {e}")
        print("Please update the 'VITAL_VST3_PATH' variable in your main script.")
        return # Exit the function if plugin fails to load

    # --- Load the base .vstpreset file into the loaded plugin instance ---
    try:
        vital_plugin_instance.load_preset(vital_base_preset_path)
        print(f"Successfully loaded base template preset for {timbre_name}.")
    except FileNotFoundError:
        print(f"❌ Error: The base preset file '{vital_base_preset_path}' was not found.")
        print("Please check the 'VITAL_BASE_PRESET' variable in your main script.")
        if vital_plugin_instance: del vital_plugin_instance
        return
    except Exception as e:
        print(f"❌ Failed to load base preset '{vital_base_preset_path}' into Vital plugin for {timbre_name}. Error: {e}")
        print("Ensure the .vstpreset file is valid and corresponds to Vital.")
        if vital_plugin_instance: del vital_plugin_instance
        return

    # --- Read JSONL file and render audio for each preset ---
    print(f"\nProcessing presets from '{preset_jsonl_file}' for '{timbre_name}' and rendering audio...")
    rendered_count = 0

    try:
        with open(preset_jsonl_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f):
                try:
                    preset_params = json.loads(line.strip())
                    
                    # --- Random MIDI Note Selection within the specified range ---
                    selected_midi_note = random.randint(min_midi_note, max_midi_note)
                    
                    # Apply each parameter to the plugin instance
                    # Make sure the plugin is reset to base before applying new params
                    vital_plugin_instance.load_preset(vital_base_preset_path) # Reset to base
                    for param_name, param_value in preset_params.items():
                        try:
                            setattr(vital_plugin_instance, param_name, param_value)
                        except AttributeError:
                            # print(f"    ⚠️ Warning: Parameter '{param_name}' not found on plugin. Skipping.") # Too verbose
                            pass
                        except Exception as set_e:
                            print(f"    ❌ Error setting '{param_name}' to '{param_value}': {set_e}")
                            print(f"    (Preset {line_num + 1} for {timbre_name})")
                    
                    # Render the audio
                    midi_messages = [
                        Message("note_on", note=selected_midi_note, velocity=VELOCITY, time=0),
                        Message("note_off", note=selected_midi_note, velocity=VELOCITY, time=DURATION_SECONDS)
                    ]
                    audio = vital_plugin_instance(
                        midi_messages=midi_messages,
                        duration=DURATION_SECONDS,
                        sample_rate=SAMPLE_RATE,
                        num_channels=2, # Vital is stereo
                        buffer_size=BUFFER_SIZE
                    )

                    # Save the rendered audio to a WAV file
                    # Create a simple hash of the parameters and note for a unique filename
                    # Ensure consistent hashing by sorting keys and including the note
                    hash_input = json.dumps(preset_params, sort_keys=True) + str(selected_midi_note)
                    params_hash = hashlib.md5(hash_input.encode('utf-8')).hexdigest()[:8]
                    
                    # Filename: preset_XX_noteYY_hash.wav to match previous structure
                    output_audio_filename = os.path.join(output_folder, f"preset_{line_num + 1:02d}_note{selected_midi_note}_{params_hash}.wav")
                    
                    # soundfile.write expects [samples, channels] for multi-channel
                    sf.write(output_audio_filename, audio.T, SAMPLE_RATE)
                    # print(f"  ✅ Audio saved to: {output_audio_filename}") # Too verbose

                    # --- NEW: Prepare and write to combined dataset JSONL ---
                    combined_entry = preset_params.copy() # Make a copy to not modify original
                    combined_entry['timbre'] = timbre_name
                    combined_entry['midi_note'] = selected_midi_note
                    # Store the path relative to the 'data' folder for portability
                    combined_entry['audio_clip_path'] = str(Path(output_audio_filename)) # Full absolute path is stored

                    json.dump(combined_entry, combined_dataset_outfile_handle)
                    combined_dataset_outfile_handle.write('\n')
                    
                    rendered_count += 1

                except json.JSONDecodeError as jd_e:
                    print(f"❌ Error parsing JSON on line {line_num + 1} in '{preset_jsonl_file}': {jd_e}. Skipping line.")
                except Exception as render_e:
                    print(f"❌ An error occurred during rendering/saving for preset on line {line_num + 1} in '{preset_jsonl_file}': {render_e}. Skipping preset.")
                    traceback.print_exc() # Print full traceback for unexpected errors

    except FileNotFoundError:
        print(f"❌ Error: Presets JSONL file '{preset_jsonl_file}' not found. Please ensure it's in the correct directory.")
    except Exception as e:
        print(f"❌ An unexpected error occurred while reading the JSONL file '{preset_jsonl_file}': {e}")
        traceback.print_exc()
    finally:
        if vital_plugin_instance:
            del vital_plugin_instance # Explicitly delete the plugin instance to release resources
            print(f"Plugin instance for {timbre_name} unloaded.")

    print(f"--- Finished rendering {rendered_count} audio files for {timbre_name}. ---")

# --- Main execution part ---
if __name__ == "__main__":
    # --- IMPORTANT: Update these paths to your actual Vital plugin and base preset ---
    VITAL_VST3_PATH = r"C:\Program Files\Common Files\VST3\Vital.vst3" # <--- YOU MUST SET THIS! # <<< UPDATE THIS TO YOUR VITAL VST3 PATH
    VITAL_BASE_PRESET = r"C:\Users\Splinter\Documents\Ableton\User library\User Library\Presets\Instruments\vital\newTempateData2.vstpreset" # <<< UPDATE THIS TO YOUR VITAL BASE PRESET PATH

    MASTER_OUTPUT_DIR = "data/generated_wavs" # Root folder for all generated WAVs
    COMBINED_DATASET_JSONL = "data/combined_dataset.jsonl" # Path for the single combined dataset file

    # --- Define configurations for each timbre (JSONL file, output subfolder, MIDI range) ---
    # MIDI ranges based on our previous discussion:
    # Bass: C0-C2 (MIDI 12-36)
    # Pads: C2-C4 (MIDI 36-60)
    # Percs: C1-C5 (MIDI 24-72)
    # Leads: C3-C6 (MIDI 48-84)
    # Random: C0-C6 (MIDI 12-84)
    timbre_configs = {
        "bass": {
            "jsonl_file": "random_bass_presets.jsonl",
            "min_midi": 12, "max_midi": 36
        },
        "lead": {
            "jsonl_file": "random_lead_presets.jsonl",
            "min_midi": 48, "max_midi": 84
        },
        "pad": {
            "jsonl_file": "random_pad_presets.jsonl",
            "min_midi": 36, "max_midi": 60
        },
        "percs": {
            "jsonl_file": "random_percs_presets.jsonl",
            "min_midi": 24, "max_midi": 72
        },
        "random": {
            "jsonl_file": "random_random_presets.jsonl",
            "min_midi": 12, "max_midi": 84
        }
    }

    # Ensure the master output directory for all WAVs exists
    os.makedirs(MASTER_OUTPUT_DIR, exist_ok=True)

    # Open the combined dataset JSONL file ONCE in write mode.
    # All timbre data will be appended to this single file.
    print(f"Opening combined dataset file: {COMBINED_DATASET_JSONL}")
    with open(COMBINED_DATASET_JSONL, 'w', encoding='utf-8') as combined_f:
        for timbre_name, config in timbre_configs.items():
            print(f"\n--- Starting rendering for {timbre_name.upper()} sounds ---")
            render_vital_audio(
                vital_vst3_plugin_path=VITAL_VST3_PATH,
                vital_base_preset_path=VITAL_BASE_PRESET,
                timbre_name=timbre_name,
                preset_jsonl_file=config["jsonl_file"],
                output_audio_base_folder=MASTER_OUTPUT_DIR,
                combined_dataset_outfile_handle=combined_f,
                min_midi_note=config["min_midi"],
                max_midi_note=config["max_midi"]
            )
            print(f"--- Finished rendering for {timbre_name.upper()} sounds ---")

    print(f"\nAll audio generation complete. Combined dataset saved to '{COMBINED_DATASET_JSONL}'")