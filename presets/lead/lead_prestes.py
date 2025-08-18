from presets.preset import generate_presets

if __name__ == "__main__":
    generate_presets(
        timbre_json_file="timbre ranges/lead_core_ranges.json",
        output_file="random_lead_presets.jsonl",
        ranges_dir="ranges",
        num_presets=5000
    )
