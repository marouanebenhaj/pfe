import librosa
import numpy as np

# 1. Load the audio file
# Replace 'your_audio_file.wav' with the path to your clip
y, sr = librosa.load(r'C:\Users\Khalil\Downloads\organ-bass_C.wav', sr=None)

# 2. Estimate the pitch (F0) using the pYIN algorithm (robust for singing/speech)
# This will return a time series of frequencies in Hertz
f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sr)

# 3. Find the dominant pitch (e.g., the median of all voiced pitches)
# Filtering out unvoiced segments (where f0 is NaN)
voiced_f0 = f0[~np.isnan(f0)] 
if len(voiced_f0) > 0:
    # The estimated average pitch in Hertz
    median_pitch_hz = np.median(voiced_f0) 
    print(f"Estimated Pitch (Hz): {median_pitch_hz:.2f} Hz")
else:
    median_pitch_hz = None
    print("No clear pitch detected.")
if median_pitch_hz is not None:
    # 4. Convert the pitch from Hertz to the nearest MIDI note number (0-127)
    midi_note_number = librosa.hz_to_midi(median_pitch_hz)
    
    # 5. Convert the MIDI number to a standard musical notation (e.g., A4, C5)
    note_name = librosa.midi_to_note(midi_note_number)
    
    # The MIDI note number is often a float, so we round it for the exact note
    print(f"Exact MIDI Note Number (Rounded): {int(round(midi_note_number))}")
    print(f"Musical Note Name: {note_name}")