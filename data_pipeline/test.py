import numpy as np

# Path to your normalized spectrogram
path = r"C:/Users/Splinter/Documents/marwenPFE/dataset/data_pipeline/data/spectrograms/norm_spectrograms/lead_00008_note65_norm.npy"

# Load the spectrogram
spec = np.load(path)

# Print shape and dtype
print(f"Spectrogram shape: {spec.shape}")
print(f"Spectrogram dtype: {spec.dtype}")

# (Optional) inspect min/max values to confirm normalization
print(f"Min: {spec.min():.4f}, Max: {spec.max():.4f}")
