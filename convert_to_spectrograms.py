import os
import json
import librosa
import numpy as np
import shutil

def process_dataset_to_spectrograms(input_jsonl_path, audio_base_dir, output_dir):
    """
    Processes a JSONL dataset, converts audio clips to Mel spectrograms,
    and updates the metadata file with the spectrogram paths.
    
    Args:
        input_jsonl_path (str): Path to the original JSONL file.
        audio_base_dir (str): This argument is now redundant but kept for clarity.
        output_dir (str): Directory where the new data will be saved.
    """
    
    # --- 1. Directory Setup ---
    spectrograms_dir = os.path.join(output_dir, 'spectrograms')
    new_jsonl_path = os.path.join(output_dir, os.path.basename(input_jsonl_path))
    
    # Create the necessary directories if they don't exist
    print(f"Creating output directories: {output_dir} and {spectrograms_dir}")
    os.makedirs(spectrograms_dir, exist_ok=True)
    
    # Copy the original JSONL file to the new output directory
    print(f"Copying JSONL file to: {new_jsonl_path}")
    shutil.copy(input_jsonl_path, new_jsonl_path)
    
    # --- 2. Spectrogram Generation and Metadata Update ---
    print("\nStarting spectrogram generation and metadata update...")
    
    processed_data = []
    
    with open(new_jsonl_path, 'r') as infile:
        for line_number, line in enumerate(infile, 1):
            try:
                data = json.loads(line)
                
                # --- CORRECTED LINE ---
                # Use the path directly from the JSONL file as it's already relative
                audio_clip_path = data['audio_clip_path']
                # The line below is no longer needed:
                # audio_clip_path = os.path.join(audio_base_dir, os.path.basename(data['audio_clip_path']))

                # Use a unique name for the spectrogram file
                spectrogram_filename = os.path.splitext(os.path.basename(audio_clip_path))[0] + '.npy'
                spectrogram_path = os.path.join(spectrograms_dir, spectrogram_filename)
                
                # Load the audio and generate the Mel spectrogram
                y, sr = librosa.load(audio_clip_path, sr=None)
                mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
                
                # Convert to a decibel scale
                log_mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)
                
                # Save the spectrogram as a .npy file
                np.save(spectrogram_path, log_mel_spectrogram)
                
                # Update the JSON object with the new spectrogram path
                data['spectrogram_path'] = spectrogram_path
                processed_data.append(data)
                
                if (line_number) % 1000 == 0:
                    print(f"Processed {line_number} clips.")

            except Exception as e:
                print(f"Error processing line {line_number}: {e}")
                continue
    
    # --- 3. Save the Final Updated JSONL File ---
    print("\nWriting updated JSONL file...")
    with open(new_jsonl_path, 'w') as outfile:
        for item in processed_data:
            outfile.write(json.dumps(item) + '\n')
            
    print("\nProcessing complete! 🎉")
    print(f"Updated JSONL file saved at: {new_jsonl_path}")
    print(f"Spectrograms saved to: {spectrograms_dir}")


### --- Configuration --- ###
# Adjust these paths to match your project's directory structure
INPUT_JSONL = 'data/combined_dataset.jsonl'
# This variable is no longer used, but keeping it for context
AUDIO_BASE_DIR = 'data/generated_wavs' 
OUTPUT_DIR = 'specData'

if __name__ == '__main__':
    process_dataset_to_spectrograms(INPUT_JSONL, AUDIO_BASE_DIR, OUTPUT_DIR)