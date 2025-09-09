STUDY_PARAMETERS = [
    "oscillator_1_wave_frame",
    "oscillator_1_level",
    "envelope_1_attack",
    "envelope_1_decay",
    "filter_1_cutoff",
    "filter_1_resonance",
    "filter_2_cutoff",
    "filter_2_resonance",
    "lfo_1_frequency",
    "oscillator_1_unison_voices",
    "oscillator_1_unison_detune",
    "oscillator_2_wave_frame",
    "oscillator_2_level",
    "sample_level",
    "reverb_mix",
]

DISCRETE_PARAMETERS = [
    "envelope_1_attack",
    "envelope_1_decay",
    "filter_1_cutoff",
    "filter_2_cutoff",
    "oscillator_1_unison_voices",
    "lfo_1_frequency",
]

NORMALIZATION_CONFIG = {
  "pitch": {
    "min": 12,
    "max": 84,
    "scale": "linear"
  },
  "parameters": {
    "envelope_1_attack": {
      "min": 0.0,
      "max": 2.0,
      "scale": "log10",
      "unit": "secs",
      "resolution": 1001
    },
    "envelope_1_decay": {
      "min": 0.0,
      "max": 8.0,
      "scale": "log10",
      "unit": "secs",
      "resolution": 1001
    },
    "filter_1_cutoff": {
      "min": -52.0,
      "max": 76.0,
      "scale": "linear",
      "unit": "semitones",
      "resolution": 1001
    },
    "filter_1_resonance": {
      "min": 0.0,
      "max": 100.0,
      "scale": "linear"
    },
    "filter_2_cutoff": {
      "min": -52.0,
      "max": 76.0,
      "scale": "linear",
      "unit": "semitones",
      "resolution": 1001
    },
    "filter_2_resonance": {
      "min": 0.0,
      "max": 100.0,
      "scale": "linear"
    },
    "lfo_1_frequency": {
      "min": 0.01,
      "max": 4.0,
      "scale": "log10",
      "unit": "secs",
      "resolution": 1001
    },
    "oscillator_1_level": {
      "min": 0.0,
      "max": 1.0,
      "scale": "linear"
    },
    "oscillator_1_unison_detune": {
      "min": 0.0,
      "max": 100.0,
      "scale": "linear",
      "unit": "semitones"
    },
    "oscillator_1_unison_voices": {
      "min": 1.0,
      "max": 10.0,
      "scale": "linear",
      "resolution": 10
    },
    "oscillator_1_wave_frame": {
      "min": 0.0,
      "max": 256.0,
      "scale": "linear"
    },
    "oscillator_2_level": {
      "min": 0.0,
      "max": 1.0,
      "scale": "linear"
    },
    "oscillator_2_wave_frame": {
      "min": 0.0,
      "max": 256.0,
      "scale": "linear"
    },
    "reverb_mix": {
      "min": 0.0,
      "max": 100.0,
      "scale": "linear",
      "unit": "percent"
    },
    "sample_level": {
      "min": 0.0,
      "max": 1.0,
      "scale": "linear"
    }
  }
}
