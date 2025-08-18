from presets.preset import generate_presets

if __name__ == "__main__":
    generate_presets(
        timbre_json_file="timbre ranges/pad_core_ranges.json",
        output_file="random_pad_presets.jsonl",
        ranges_dir="ranges",
        num_presets=5000
    )
