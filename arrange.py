import json
import shutil
import os
from pathlib import Path

# Create data directory if it doesn't exist
os.makedirs('data', exist_ok=True)

# Copy generated_wavs folder to data folder
if os.path.exists('generated_wavs'):
    shutil.copytree('generated_wavs', 'data/generated_wavs', dirs_exist_ok=True)
else:
    print("Warning: 'generated_wavs' folder not found. Please ensure it exists with your audio data.")
    # You might want to exit here or handle more gracefully if the source audio doesn't exist

# Define source files and their corresponding audio folders
# The order here is important as you specified: bass, lead, pad, percs, random
source_files = {
    'random_bass_presets.jsonl': 'bass_sounds',
    'random_lead_presets.jsonl': 'lead_sounds',
    'random_pad_presets.jsonl': 'pad_sounds',
    'random_percs_presets.jsonl': 'percs_sounds',
    'random_random_presets.jsonl': 'random_sounds'
}

# Create new dataset file
dataset_path = 'data/dataset.jsonl'

print("Starting dataset creation...")
with open(dataset_path, 'w') as outfile:
    # Process each source file
    for jsonl_file, audio_folder_name in source_files.items():
        print(f"\nProcessing {jsonl_file} and {audio_folder_name}...")
        
        if not os.path.exists(jsonl_file):
            print(f"Warning: JSONL file '{jsonl_file}' not found, skipping...")
            continue
            
        audio_folder_full_path = Path('data/generated_wavs') / audio_folder_name
        
        # Check if the audio folder actually exists in the copied data
        if not os.path.exists(audio_folder_full_path):
            print(f"Warning: Audio folder '{audio_folder_full_path}' not found in 'data/generated_wavs'. Skipping processing for {jsonl_file}...")
            continue

        # --- CRITICAL CHANGE: Get sorted list of audio files in the current folder ---
        # List files, filter for .wav, and sort them. The `sorted()` function will correctly
        # order files like 'preset_01_noteX.wav', 'preset_02_noteY.wav', etc.
        audio_files_in_folder = sorted([f for f in os.listdir(audio_folder_full_path) if f.endswith('.wav')])
        
        if not audio_files_in_folder:
            print(f"Warning: No WAV files found in '{audio_folder_full_path}'. Skipping {jsonl_file}.")
            continue

        # Read and process each line from source file
        with open(jsonl_file, 'r') as infile:
            for i, line in enumerate(infile):
                try:
                    preset = json.loads(line.strip())

                    # --- MATCHING BY ORDER/INDEX ---
                    # The 'i' (line index) corresponds to the 'i'-th WAV file in the sorted list.
                    if i < len(audio_files_in_folder):
                        actual_wav_filename = audio_files_in_folder[i]
                    else:
                        print(f"Warning: No corresponding WAV file found for preset from {jsonl_file} line {i+1}. "
                              f"Expected file index {i} but only {len(audio_files_in_folder)} WAVs found in {audio_folder_full_path}. Skipping preset.")
                        continue # Skip this preset if no matching WAV file is found

                    # Construct the full path to the audio clip within the 'data/generated_wavs' folder
                    full_audio_clip_path = audio_folder_full_path / actual_wav_filename
                    
                    # Add audio clip path to the preset dictionary
                    preset['audio_clip'] = str(full_audio_clip_path)
                    
                    # --- OPTIONAL: Verify if the audio file actually exists (good for debugging) ---
                    if not full_audio_clip_path.exists():
                        print(f"Warning: Audio file '{full_audio_clip_path}' was expected but not found on disk. Skipping this preset.")
                        continue # This case indicates a deeper issue, but good to catch

                    # Write to dataset file
                    json.dump(preset, outfile)
                    outfile.write('\n')

                except json.JSONDecodeError as e:
                    print(f"Error decoding JSON on line {i+1} in {jsonl_file}: {e}. Skipping line.")
                except IndexError as e:
                    # This happens if audio_files_in_folder is shorter than JSONL file
                    print(f"Index error for line {i+1} in {jsonl_file}: {e}. Mismatch between JSONL and WAV count. Skipping line.")
                except Exception as e:
                    print(f"An unexpected error occurred processing line {i+1} in {jsonl_file}: {e}. Skipping line.")

print("\nDataset creation completed.")