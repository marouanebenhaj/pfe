import pedalboard
from pedalboard import load_plugin
import json
import os

# --- Configuration ---
# 1. IMPORTANT: Replace this with the ACTUAL PATH to your Vital VST3 PLUGIN FILE (e.g., Vital.vst3)
VITAL_VST3_PLUGIN_PATH = r"C:\Program Files\Common Files\VST3\Vital.vst3"  # <--- YOU MUST SET THIS!

# 2. IMPORTANT: Replace this with the FULL PATH to a Vital .vstpreset file.
# This preset is loaded to ensure the plugin is initialized, though its content
# doesn't affect the extraction of parameter definitions.
VITAL_PRESET_FILE_PATH = r"C:\Users\Splinter\Documents\Ableton\User library\User Library\Presets\Instruments\vital\newTempateData.vstpreset"  # <--- YOU MUST SET THIS!

# Output file for the extracted filter resonance values
OUTPUT_JSON_FILENAME = "envelope_valid_values.json" # Changed for Filter 1 Resonance

# Target parameter name for which to retrieve and filter values
PARAM_NAME = "envelope_1_decay" # Changed to lfo_1_frequency

# Desired numerical range for filtering the parameter's valid values
# Based on your observation: 0% to 100% for resonance.
DESIRED_MIN_VAL = 0.0
DESIRED_MAX_VAL = 32

# --- Helper function to parse parameter value string to float for filtering ---
# Adapted to handle percentage strings.
def parse_param_string_to_float(value_str):
    """
    Parses a parameter string (e.g., "50%", "50 Hz", "1.2 secs")
    into its float numerical representation.
    """
    value_str = str(value_str).strip() # Ensure it's a string and strip whitespace

    if value_str.endswith('%'):
        return float(value_str.replace('%', ''))
    elif 'semitones' in value_str:
        return float(value_str.replace(' semitones', ''))
    elif 'Hz' in value_str:
        return float(value_str.replace(' Hz', ''))
    elif 'kHz' in value_str:
        return float(value_str.replace(' kHz', '')) * 1000.0
    elif 'secs' in value_str:
        return float(value_str.replace(' secs', ''))
    # Add other units as needed (e.g., 'dB', 'v')
    
    try:
        return float(value_str)  # Fallback for pure numerical strings
    except ValueError:
        raise ValueError(f"Could not parse '{value_str}' to float. Check expected units or format.")


# --- Main script execution ---
def main():
    vital_plugin_instance = None
    try:
        # Step 1: Load the Vital VST3 Plugin
        print(f"Attempting to load Vital VST3 plugin from: {VITAL_VST3_PLUGIN_PATH}")
        vital_plugin_instance = load_plugin(VITAL_VST3_PLUGIN_PATH)
        print(f"Successfully loaded Vital VST3 plugin: {vital_plugin_instance.name}")

        # Step 2: Load a .vstpreset file into the loaded plugin instance
        print(f"Attempting to load preset from: {VITAL_PRESET_FILE_PATH}")
        vital_plugin_instance.load_preset(VITAL_PRESET_FILE_PATH)
        print(f"Successfully loaded preset from: {VITAL_PRESET_FILE_PATH}")

        # Step 3: Retrieve and Filter Valid Values (as strings/numbers) for the Parameter
        print(f"\nRetrieving valid values for '{PARAM_NAME}'...")
        
        param_obj = None
        try:
            param_obj = getattr(vital_plugin_instance, PARAM_NAME)
        except AttributeError:
            print(f"Error: Parameter '{PARAM_NAME}' not found on the Vital plugin instance.")
            print("Please check the parameter name and ensure it's accessible via Pedalboard.")
            return

        # Check if the parameter has valid_values and if it's not empty
        if not hasattr(param_obj, 'valid_values') or not param_obj.valid_values:
            print(f"Warning: Parameter '{PARAM_NAME}' does not have a 'valid_values' attribute or it is empty.")
            # If it's truly continuous and doesn't have discrete `valid_values`,
            # you might just want to store its min/max range directly.
            if hasattr(param_obj, 'range') and param_obj.range is not None:
                min_range_val = param_obj.range.minimum if hasattr(param_obj.range, 'minimum') else 'N/A'
                max_range_val = param_obj.range.maximum if hasattr(param_obj.range, 'maximum') else 'N/A'
                print(f"It appears to be a continuous parameter with range: {min_range_val} to {max_range_val}")
                # You might decide to just output these two values if no discrete steps exist
                # For this script, we'll exit as it's looking for a list of discrete values.
            return

        # Get the list of all valid raw values (Pedalboard might return them as numbers or strings)
        # Convert all to string first for consistent processing, then parse to float.
        all_valid_raw_values = [v for v in param_obj.valid_values]
        print(f"Found {len(all_valid_raw_values)} total raw values for '{PARAM_NAME}'.")

        # Filter these values based on their float interpretation
        filtered_valid_numeric_values = []
        for raw_val in all_valid_raw_values:
            try:
                float_val = parse_param_string_to_float(raw_val)
                if DESIRED_MIN_VAL <= float_val <= DESIRED_MAX_VAL:
                    filtered_valid_numeric_values.append(float_val) # Keep as float/number
            except ValueError as ve:
                print(f"Warning: {ve}. Skipping value '{raw_val}'.")
                continue
        
        if not filtered_valid_numeric_values:
            print(f"ERROR: No valid numeric values found for '{PARAM_NAME}' within the range {DESIRED_MIN_VAL} to {DESIRED_MAX_VAL}.")
            return
        
        # Sort the values to ensure order, which can be helpful for analysis
        filtered_valid_numeric_values.sort()

        print(f"Filtered {len(filtered_valid_numeric_values)} valid numeric values for '{PARAM_NAME}' within range {DESIRED_MIN_VAL} to {DESIRED_MAX_VAL}.")

        # Step 4: Save the filtered numeric values to a JSON file
        with open(OUTPUT_JSON_FILENAME, 'w', encoding='utf-8') as f:
            json.dump(filtered_valid_numeric_values, f, indent=4, ensure_ascii=False)
        print(f"\nSuccessfully saved filtered valid '{PARAM_NAME}' values to '{OUTPUT_JSON_FILENAME}'")
        print(f"Please use this newly generated JSON file in your audio generation script.")

    except FileNotFoundError as e:
        print(f"Error: A file was not found - {e}")
        print("Please check plugin and preset paths.")
    except Exception as e:
        print(f"An unexpected error occurred during script execution: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if vital_plugin_instance:
            del vital_plugin_instance  # Ensure the plugin resources are released
            print("\nPlugin instance unloaded.")

    print("\nScript finished.")

if __name__ == "__main__":
    main()