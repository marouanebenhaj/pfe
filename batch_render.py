from pedalboard import load_plugin
from mido import Message
import numpy as np
import soundfile as sf
import os
import json
import hashlib # For creating a unique hash for filenames (optional, but good practice)

# --- Configuration ---
# 1. IMPORTANT: Replace this with the ACTUAL PATH to your Vital VST3 PLUGIN FILE (e.g., Vital.vst3)
VITAL_VST3_PLUGIN_PATH = r"C:\Program Files\Common Files\VST3\Vital.vst3" # <--- YOU MUST SET THIS!

# 2. IMPORTANT: Replace this with the FULL PATH to your BASE Vital .vstpreset file
# This preset will be loaded first to ensure a consistent starting point before applying random params.
VITAL_PRESET_FILE_PATH = r"C:\Users\Splinter\Documents\Ableton\User library\User Library\Presets\Instruments\vital\newTempateData2.vstpreset" # <--- YOU MUST SET THIS!

# 3. Path to the JSONL file containing the randomized presets
RANDOM_PRESETS_JSONL_FILE = "random_percs_presets.jsonl" # This should be in the same directory as this script

OUTPUT_FOLDER = "generated_wavs/percs" # Folder to save the generated audio files
SAMPLE_RATE = 44100   # Standard audio sample rate
DURATION_SECONDS = 4  # How long each note will play (including release)
MIDI_NOTE_C4 = 48     # MIDI note number for C2
VELOCITY = 100        # MIDI velocity (0-127)
BUFFER_SIZE = 512     # Audio buffer size for rendering

# --- Create output folder if it doesn't exist ---
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)
    print(f"Created output folder: {OUTPUT_FOLDER}")

# --- Load the Vital VST3 Plugin ---
vital_plugin_instance = None # Initialize to None for finally block
try:
    vital_plugin_instance = load_plugin(VITAL_VST3_PLUGIN_PATH)
    print(f"Successfully loaded Vital VST3 plugin from: {VITAL_VST3_PLUGIN_PATH}")
except Exception as e:
    print(f"❌ Error loading Vital VST3 PLUGIN. Make sure the path is correct and Vital is installed: {e}")
    print("Please update the VITAL_VST3_PLUGIN_PATH variable in the script.")
    exit()

# --- Load the base .vstpreset file into the loaded plugin instance ---
try:
    vital_plugin_instance.load_preset(VITAL_PRESET_FILE_PATH)
    print(f"Successfully loaded base template preset from: {VITAL_PRESET_FILE_PATH}")
except FileNotFoundError:
    print(f"❌ Error: The base preset file '{VITAL_PRESET_FILE_PATH}' was not found.")
    print("Please check the VITAL_PRESET_FILE_PATH variable.")
    if vital_plugin_instance: del vital_plugin_instance
    exit()
except Exception as e:
    print(f"❌ Failed to load base preset '{VITAL_PRESET_FILE_PATH}' into Vital plugin. Error: {e}")
    print("Ensure the .vstpreset file is valid and corresponds to Vital.")
    if vital_plugin_instance: del vital_plugin_instance
    exit()

# --- Read JSONL file and render audio for each preset ---
print(f"\nProcessing presets from '{RANDOM_PRESETS_JSONL_FILE}' and rendering audio...")
rendered_count = 0

try:
    with open(RANDOM_PRESETS_JSONL_FILE, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            try:
                preset_params = json.loads(line.strip())
                
                print(f"\n--- Processing Preset {line_num + 1} ---")
                print("  Applying parameters:")
                
                # Apply each parameter to the plugin instance
                for param_name, param_value in preset_params.items():
                    try:
                        # Pedalboard usually handles string/float conversion for Vital's parameters correctly
                        setattr(vital_plugin_instance, param_name, param_value)
                        # print(f"    - {param_name}: Set to '{param_value}'")
                        # You can uncomment the line above to see each parameter being set
                    except AttributeError:
                        print(f"    ⚠️ Warning: Parameter '{param_name}' not found on plugin. Skipping.")
                    except Exception as set_e:
                        print(f"    ❌ Error setting '{param_name}' to '{param_value}': {set_e}")
                
                # Create MIDI messages for a sustained C4 note
                midi_messages = [
                    Message("note_on", note=MIDI_NOTE_C4, velocity=VELOCITY, time=0),
                    Message("note_off", note=MIDI_NOTE_C4, velocity=VELOCITY, time=DURATION_SECONDS)
                ]

                # Render the audio
                audio = vital_plugin_instance(
                    midi_messages=midi_messages,
                    duration=DURATION_SECONDS,
                    sample_rate=SAMPLE_RATE,
                    num_channels=2, # Vital is stereo
                    buffer_size=BUFFER_SIZE
                )
                print("  Audio rendering complete.")

                # Save the rendered audio to a WAV file
                # Create a simple hash of the parameters for a unique, descriptive filename
                # Convert the dict to a sorted JSON string to ensure consistent hashing
                params_hash = hashlib.md5(json.dumps(preset_params, sort_keys=True).encode('utf-8')).hexdigest()[:8]
                output_audio_filename = os.path.join(OUTPUT_FOLDER, f"preset_{line_num + 1:02d}_{params_hash}.wav")
                
                # soundfile.write expects [samples, channels] for multi-channel
                sf.write(output_audio_filename, audio.T, SAMPLE_RATE)
                print(f"  ✅ Audio saved to: {output_audio_filename}")
                rendered_count += 1

            except json.JSONDecodeError as jd_e:
                print(f"❌ Error parsing JSON on line {line_num + 1}: {jd_e}. Skipping line.")
            except Exception as render_e:
                print(f"❌ An error occurred during rendering for preset on line {line_num + 1}: {render_e}. Skipping preset.")
                import traceback
                traceback.print_exc() # Print full traceback for unexpected errors

except FileNotFoundError:
    print(f"❌ Error: Random presets JSONL file '{RANDOM_PRESETS_JSONL_FILE}' not found. Please ensure it's in the correct directory.")
except Exception as e:
    print(f"❌ An unexpected error occurred while reading the JSONL file: {e}")
finally:
    if vital_plugin_instance:
        del vital_plugin_instance # Explicitly delete the plugin instance to release resources
        print("\nPlugin instance unloaded.")

print(f"\n--- Script finished. Total {rendered_count} audio files rendered. ---")