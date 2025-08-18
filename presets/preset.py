import json
import random
import os

def generate_presets(timbre_json_file, output_file, num_presets=5000, seed=42, ranges_dir=None, discrete_param_files=None):
    """
    Generates randomized Vital presets based on a per-timbre JSON core-range file.
    
    Args:
        timbre_json_file (str): Path to the JSON file containing core ranges for each parameter.
        output_file (str): Path to write the generated presets in JSONL format.
        num_presets (int): Number of presets to generate. Default is 5000.
        seed (int): Random seed for reproducibility. Default is 42.
        ranges_dir (str): Directory containing valid-values JSON files. Optional if discrete_param_files provided.
        discrete_param_files (dict): Mapping of parameter names to their valid-values JSON file paths.
                                      If None, a default mapping under ranges_dir will be used.
    """
    random.seed(seed)
    
    # Default valid-values files if not provided
    if discrete_param_files is None:
        if ranges_dir is None:
            raise ValueError("Either ranges_dir or discrete_param_files must be provided.")
        discrete_param_files = {
            "envelope_1_attack": os.path.join(ranges_dir, "envelope_valid_values.json"),
            "envelope_1_decay":  os.path.join(ranges_dir, "envelope_valid_values.json"),
            "envelope_1_sustain": os.path.join(ranges_dir, "sustain.json"),
            "filter_1_cutoff":   os.path.join(ranges_dir, "filter_cutoff_values.json"),
            "filter_2_cutoff":   os.path.join(ranges_dir, "filter_cutoff_values.json"),
            "lfo_1_frequency":   os.path.join(ranges_dir, "lfo_1_frequency_values.json"),
            "oscillator_1_unison_voices": os.path.join(ranges_dir, "unison_voices.json"),
        }
    
    # Helper to parse numeric from string (e.g. "0.433 secs" -> 0.433)
    def parse_value(v):
        s = v.strip()
        if "secs" in s:
            return float(s.replace(" secs", ""))
        if "semitones" in s:
            return float(s.replace(" semitones", ""))
        if s.endswith('v'):  # voices, e.g. "2v"
            return float(s[:-1])
        return float(s)
    
    # Load timbre core ranges
    with open(timbre_json_file, 'r') as f:
        timbre_ranges = json.load(f)
    
    # Load discrete valid-value strings
    discrete_str_vals = {}
    for param, path in discrete_param_files.items():
        try:
            with open(path, 'r') as f:
                discrete_str_vals[param] = json.load(f)
        except:
            discrete_str_vals[param] = []
    
    # Generate presets and write to JSONL
    with open(output_file, 'w', encoding='utf-8') as out:
        for _ in range(num_presets):
            preset = {}
            for entry in timbre_ranges:
                name = entry["name"]
                lo, hi = entry["min"], entry["max"]
    
                # For discrete parameters, pick a valid string within range
                if name in discrete_str_vals and discrete_str_vals[name]:
                    valid = [s for s in discrete_str_vals[name] if lo <= parse_value(s) <= hi]
                    if valid:
                        preset[name] = random.choice(valid)
                        continue
    
                # Fallback: uniform numeric sampling
                preset[name] = random.uniform(lo, hi)
    
            out.write(json.dumps(preset) + "\n")
    
    print(f"Generated {num_presets} presets in '{output_file}'")


# Example usage:
# generate_presets(
#     timbre_json_file="C:/path/to/bass_core_ranges.json",
#     output_file="random_bass_presets.jsonl",
#     ranges_dir="C:/path/to/ranges",
#     num_presets=5000
# )

