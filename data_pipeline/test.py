import librosa
import numpy as np

# 1. Load the audio file
# Replace 'your_audio_file.wav' with the path to your clip
y, sr = librosa.load('C:\Users\Khalil\Downloads\organ-bass_C.wav', sr=None) 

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