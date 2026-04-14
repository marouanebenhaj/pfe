from pathlib import Path

VITAL_VST3_PLUGIN_PATH = r"C:\Program Files\Common Files\VST3\Vital.vst3"

# Resolved relative to this file: synthInvV2/data_pipeline/config/ → up 3 levels to SynthInv/
_REPO_ROOT = Path(__file__).resolve().parents[3]
VITAL_PRESET_FILE_PATH = str(_REPO_ROOT / "synthInvV1" / "vital_moog_style.vstpreset")

MIDI_INFO = {
    "SAMPLE_RATE": 44100,
    "DURATION_SECONDS": 4,
    "VELOCITY": 100,
    "BUFFER_SIZE": 512,
}
