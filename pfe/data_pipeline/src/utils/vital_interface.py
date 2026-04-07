import json
from pedalboard import load_plugin
from config.vital_config import VITAL_VST3_PLUGIN_PATH
from src.utils.logger import get_logger
import json
from config.file_paths import VITAL_ALL_PARAMETERS, STUDY_PARAMETERS as STUDY_PARAMETERS_PATH
from config.parameters_config import STUDY_PARAMETERS
from config.file_paths import DISCRETE_VALUES_TEMPLATE
from src.utils.logger import get_logger
import os

logger = get_logger(__name__)

def extract_vital_parameters(output_json=None):
    """
    Load the Vital VST3 plugin and extract basic parameter info.

    Args:
        plugin_path (str): Path to the Vital VST3 plugin.
        output_json (str, optional): Path to save the extracted parameters as JSON.

    Returns:
        dict: Dictionary of parameters with fields: index, min, max
    """
    vital_plugin = None
    params_dict = {}
    
    try:
        print(f"Attempting to load Vital Plugin from: {VITAL_VST3_PLUGIN_PATH}")
        vital_plugin = load_plugin(VITAL_VST3_PLUGIN_PATH)
        print(f"Successfully loaded Vital Plugin: {vital_plugin.name}")

        for key, param in vital_plugin.parameters.items():
            r = tuple(param.range)
            params_dict[key] = {
                "index": param.index,
                "min": r[0],
                "max": r[1]
            }

        if output_json:
            with open(output_json, "w") as f:
                json.dump(params_dict, f, indent=4)
            print(f"Parameters saved to {output_json}")

        return params_dict

    except FileNotFoundError:
        print(f"❌ Error: Vital VST3 plugin not found at '{VITAL_VST3_PLUGIN_PATH}'. Please check the path.")
    except Exception as e:
        print(f"❌ An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if vital_plugin:
            del vital_plugin




def filter_study_parameters():
    """
    Load all Vital parameters (vital_all_parameters.json),
    filter only the ones listed in parameters_config.STUDY_PARAMETERS,
    and save them into study_parameters.json.
    """
    try:
        with open(VITAL_ALL_PARAMETERS, "r", encoding="utf-8") as f:
            all_params = json.load(f)
        logger.info(f"Loaded {len(all_params)} parameters from {VITAL_ALL_PARAMETERS}")

        filtered = {}
        found_names = set()
        for name ,param in all_params.items():
            if name in STUDY_PARAMETERS:
                filtered[name]={
                    "index": param.get("index"),
                    "min": param.get("min"),
                    "max": param.get("max"),
                }
                found_names.add(name)

        missing = set(STUDY_PARAMETERS) - found_names
        if missing:
            logger.warning(f"⚠️ Missing {len(missing)} study parameters: {missing}")
        else:
            logger.info("✅ All study parameters found.")

        STUDY_PARAMETERS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(STUDY_PARAMETERS_PATH, "w", encoding="utf-8") as f:
            json.dump(filtered, f, indent=4, ensure_ascii=False)

        logger.info(f"🎉 Saved {len(filtered)} study parameters to {STUDY_PARAMETERS_PATH}")
        return True

    except Exception as e:
        logger.error(f"❌ Failed to filter study parameters: {e}", exc_info=True)
        return False

def extract_discrete_values():
    """
    Extract valid values for each discrete parameter in the study parameters.
    If a parameter has no min/max range, query Vital to fetch its discrete values
    and save them to a JSON file.
    """
    plugin = None
    try:
        # Load study parameters
        with open(STUDY_PARAMETERS_PATH, "r", encoding="utf-8") as f:
            study_params = json.load(f)
        logger.info(f"Loaded {len(study_params)} parameters")

        # Load Vital plugin
        plugin = load_plugin(VITAL_VST3_PLUGIN_PATH)
        logger.info("✅ Loaded Vital plugin successfully")

        extracted_count = 0

        # Iterate over parameter name and data
        for param_name, param_data in study_params.items():
            # Check if parameter has explicit min/max range
            min_val = param_data.get("min")
            max_val = param_data.get("max")
            has_range = min_val is not None and max_val is not None

            # Skip parameters that already have a defined range
            if has_range:
                logger.info(f"Parameter '{param_name}' has explicit range ({min_val}-{max_val}), skipping")
                continue

            logger.info(f"Processing parameter: {param_name}")

            try:
                # Get parameter object
                param_obj = getattr(plugin, param_name)
                
                # Extract discrete values
                discrete_values = None
                if hasattr(param_obj, 'valid_values') and param_obj.valid_values:
                    discrete_values = list(param_obj.valid_values)
                    logger.info(f"Found {len(discrete_values)} discrete values for '{param_name}'")

                if discrete_values:
                    # Create output path and directory
                    out_path = str(DISCRETE_VALUES_TEMPLATE).format(param_name=param_name)
                    out_dir = os.path.dirname(out_path)
                    os.makedirs(out_dir, exist_ok=True)

                    # Save discrete values to JSON
                    output_data = {
                        "parameter_name": param_name,
                        "values": discrete_values
                    }

                    with open(out_path, "w", encoding="utf-8") as f:
                        json.dump(output_data, f, indent=2, ensure_ascii=False)

                    logger.info(f"✅ Saved discrete values for '{param_name}' → {out_path}")
                    extracted_count += 1
                else:
                    logger.warning(f"⚠️ No valid_values found for '{param_name}' - may be continuous parameter")

            except AttributeError:
                logger.warning(f"⚠️ Parameter '{param_name}' not found in plugin")
            except Exception as e:
                logger.error(f"❌ Failed to process '{param_name}': {e}")

        logger.info(f"✅ Extracted discrete values for {extracted_count} parameters")

    except Exception as e:
        logger.error(f"❌ Error in extract_discrete_values: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
    
    finally:
        if plugin:
            del plugin