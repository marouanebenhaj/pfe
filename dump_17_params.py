import json
import os

# --- Configuration ---
# Path to your original Vital parameters JSON file (provided by you previously)
INPUT_PARAMS_JSON_PATH = r"C:\Users\Splinter\Documents\marwenPFE\dataset\vital_params.json"
# Path for the new JSON file to save the filtered parameters
OUTPUT_FILTERED_PARAMS_JSON_PATH = "selected_vital_parameters.json"

# Your chosen 17 parameters (name: index)
# We'll use the names to filter, and the indices to confirm/cross-reference.
# The script will extract the actual index, min, max from the input JSON.
chosen_parameters_names = {
    "oscillator_1_wave_frame",
    "oscillator_1_level",
    "envelope_1_attack",
    "envelope_1_decay",
    "envelope_1_release",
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
}

# --- Script Logic ---
filtered_parameters_data = []

try:
    # 1. Load the original vital_params.json file
    with open(INPUT_PARAMS_JSON_PATH, 'r') as f:
        all_vital_params = json.load(f)
    print(f"Successfully loaded parameters from: {INPUT_PARAMS_JSON_PATH}")

    # 2. Iterate through all parameters and filter for the chosen ones
    found_count = 0
    for param in all_vital_params:
        param_name = param.get("name")
        if param_name in chosen_parameters_names:
            found_count += 1
            filtered_parameters_data.append({
                "name": param_name,
                "index": param.get("index"),
                "minimum": param.get("minimum"),
                "maximum": param.get("maximum"),
                "type": param.get("type") # Include type for completeness
            })
    
    print(f"Found {found_count} out of {len(chosen_parameters_names)} chosen parameters.")
    if found_count != len(chosen_parameters_names):
        print("WARNING: Not all chosen parameters were found in the input JSON. Please check names.")
        # You might want to print missing ones for debugging:
        # found_names = {p['name'] for p in filtered_parameters_data}
        # missing_names = chosen_parameters_names - found_names
        # print(f"Missing parameters: {missing_names}")


    # 3. Save the filtered data to a new JSON file
    with open(OUTPUT_FILTERED_PARAMS_JSON_PATH, 'w') as f:
        json.dump(filtered_parameters_data, f, indent=4)
    print(f"Successfully saved filtered parameters to: {OUTPUT_FILTERED_PARAMS_JSON_PATH}")

except FileNotFoundError:
    print(f"Error: Input file '{INPUT_PARAMS_JSON_PATH}' not found.")
    print("Please ensure 'vital_params.json' is in the same directory or provide the full path.")
except json.JSONDecodeError:
    print(f"Error: Could not decode JSON from '{INPUT_PARAMS_JSON_PATH}'. Please check if the file is valid JSON.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")