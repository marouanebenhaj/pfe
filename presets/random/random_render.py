from render import render_vital_audio

# Test function to verify import and usage of render_vital_audio
def test_render_vital_audio():
    VITAL_VST3_PLUGIN_PATH_GLOBAL = r"C:\\Program Files\\Common Files\\VST3\\Vital.vst3"
    VITAL_PRESET_FILE_PATH_GLOBAL = r"C:\\Users\\Splinter\\Documents\\Ableton\\User library\\User Library\\Presets\\Instruments\\vital\\newTempateData2.vstpreset"
    output_folder = "generated_wavs/random_sounds"
    random_presets_jsonl_file = "random_random_presets.jsonl"
    min_midi_note = 12  # C0
    max_midi_note = 84 # C6

    render_vital_audio(
        vital_vst3_plugin_path=VITAL_VST3_PLUGIN_PATH_GLOBAL,
        vital_preset_file_path=VITAL_PRESET_FILE_PATH_GLOBAL,
        output_folder=output_folder,
        random_presets_jsonl_file=random_presets_jsonl_file,
        min_midi_note=min_midi_note,
        max_midi_note=max_midi_note
    )

if __name__ == "__main__":
    test_render_vital_audio()

