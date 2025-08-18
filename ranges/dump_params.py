import json
import os
from pedalboard import load_plugin

# --- CONFIGURATION ---
# IMPORTANT: Replace this with the ACTUAL PATH to your Vital VST3 PLUGIN FILE (e.g., Vital.vst3)
VITAL_VST3_PLUGIN_PATH = r"C:\Program Files\Common Files\VST3\Vital.vst3" # <--- YOU MUST SET THIS!
OUTPUT_JSON_FILENAME = "vital_parameters_dump.json" # Name of the output JSON file

def dump_vital_parameters(plugin_path, output_filename):
    """
    Loads the Vital VST3 plugin, extracts information for each parameter
    (name, index, minimum, maximum, and inferred type), and saves it
    to a JSON file.
    """
    vital_plugin_instance = None
    try:
        print(f"Attempting to load Vital VST3 plugin from: {plugin_path}")
        vital_plugin_instance = load_plugin(plugin_path)
        print(f"Successfully loaded Vital VST3 plugin: {vital_plugin_instance.name}")

        parameters_data = []
        print("\nExtracting parameter information...")
        
        for name, param_obj in vital_plugin_instance.parameters.items():
            param_type = "<class 'float'>" # Default to float
            
            min_val = None
            max_val = None

            # Access min/max through the .range object's attributes
            if hasattr(param_obj, 'range') and param_obj.range is not None:
                if hasattr(param_obj.range, 'minimum') and hasattr(param_obj.range, 'maximum'):
                    min_val = param_obj.range.minimum
                    max_val = param_obj.range.maximum

            # Infer type based on available information
            if hasattr(param_obj, 'valid_values') and param_obj.valid_values:
                param_type = "<class 'str_discrete_option'>"
            elif min_val is not None and max_val is not None:
                # Check if it's likely an integer or boolean based on range
                if (isinstance(min_val, int) and isinstance(max_val, int)) or \
                   (isinstance(min_val, float) and min_val.is_integer() and isinstance(max_val, float) and max_val.is_integer()):
                    if min_val == 0.0 and max_val == 1.0 and ("switch" in name.lower() or "enabled" in name.lower() or "on" in name.lower()):
                        param_type = "<class 'bool'>"
                    else:
                        param_type = "<class 'int'>"
                # else, it defaults to float

            param_info = {
                "name": name,
                "index": param_obj.index,
                "minimum": min_val,
                "maximum": max_val,
                "type": param_type
            }
            parameters_data.append(param_info)

        # Save the extracted data to a JSON file
        with open(output_filename, 'w', encoding='utf-8') as f:
            json.dump(parameters_data, f, indent=4, ensure_ascii=False)
        
        print(f"\n✅ Successfully extracted {len(parameters_data)} parameters and saved to '{output_filename}'")

    except FileNotFoundError:
        print(f"❌ Error: Vital VST3 plugin not found at '{plugin_path}'. Please check the path.")
    except Exception as e:
        print(f"❌ An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if vital_plugin_instance:
            del vital_plugin_instance # Ensure the plugin resources are released

# --- Run the script ---
if __name__ == "__main__":
    dump_vital_parameters(VITAL_VST3_PLUGIN_PATH, OUTPUT_JSON_FILENAME)