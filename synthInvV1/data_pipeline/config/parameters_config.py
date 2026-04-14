STUDY_PARAMETERS = [
    "oscillator_1_wave_frame",
    "oscillator_1_level",
    "oscillator_1_unison_voices",
    "oscillator_1_unison_detune",
    "oscillator_2_wave_frame",
    "oscillator_2_level",
    "oscillator_2_transpose",
    "sample_level",
    "envelope_1_attack",
    "envelope_1_decay",
    "filter_1_cutoff",
    "filter_1_resonance",
    "modulation_1_amount",
    "envelope_2_attack",
    "envelope_2_decay",
    "reverb_mix",
]

DISCRETE_PARAMETERS = [
    "envelope_1_attack",
    "envelope_1_decay",
    "envelope_2_attack",
    "envelope_2_decay",
    "filter_1_cutoff",
    "oscillator_1_unison_voices",
    "oscillator_2_transpose"
]

NORMALIZATION_CONFIG = {
  "pitch": {
    "min": 12,
    "max": 84,
    "scale": "linear"
  },
  "parameters": {
    "oscillator_1_wave_frame": {"min": 0.0, "max": 256.0, "scale": "linear"},
    "oscillator_1_level": {"min": 0.0, "max": 1.0, "scale": "linear"},
    "oscillator_1_unison_voices": {"min": 1.0, "max": 8.0, "scale": "linear", "resolution": 8},
    "oscillator_1_unison_detune": {"min": 0.0, "max": 100.0, "scale": "linear", "unit": "semitones"},
    "oscillator_2_wave_frame": {"min": 0.0, "max": 256.0, "scale": "linear"},
    "oscillator_2_level": {"min": 0.0, "max": 1.0, "scale": "linear"},
    "oscillator_2_transpose": {"min": -24, "max": 24, "scale": "linear", "resolution": 49},
    "sample_level": {"min": 0.0, "max": 1.0, "scale": "linear"},
    "envelope_1_attack": {"min": 0.0, "max": 2.0, "scale": "log10", "unit": "secs", "resolution": 1001},
    "envelope_1_decay": {"min": 0.0, "max": 10.0, "scale": "log10", "unit": "secs", "resolution": 1001},
    "filter_1_cutoff": {"min": -52.0, "max": 76.0, "scale": "linear", "unit": "semitones", "resolution": 1001},
    "filter_1_resonance": {"min": 0.0, "max": 100.0, "scale": "linear"},
    "modulation_1_amount": {"min": -1.0, "max": 1.0, "scale": "linear"},
    "envelope_2_attack": {"min": 0.0, "max": 2.0, "scale": "log10", "resolution": 1001},
    "envelope_2_decay": {"min": 0.0, "max": 10.0, "scale": "log10", "resolution": 1001},
    "reverb_mix": {"min": 0.0, "max": 100.0, "scale": "linear", "unit": "percent"}
  }
}
