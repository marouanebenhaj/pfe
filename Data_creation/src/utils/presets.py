import json
import random
import os
from pathlib import Path
from src.utils.logger import get_logger
from config.file_paths import ( DISCRETE_VALUES_TEMPLATE, PRESETS_DIR, TIMBRE_RANGES_DIR)
logger = get_logger(__name__)
def load_discrete_values(param_name):
    """Load discrete values for a parameter from its JSON file."""
    discrete_file = str(DISCRETE_VALUES_TEMPLATE).format(param_name=param_name)
    try:
        with open(discrete_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get("values", [])
    except FileNotFoundError:
        logger.warning(f"Discrete values file not found for '{param_name}': {discrete_file}")
        return []
    except Exception as e:
        logger.error(f"Error loading discrete values for '{param_name}': {e}")
        return []

import re
import logging

logger = logging.getLogger(__name__)

def find_closest_discrete_value(target_value, discrete_values):
    """
    Find the closest discrete value to the target value.
    
    discrete_values can contain strings with units, e.g. "2.00002e-08 secs" or "-51.36 semitones" or "8v".
    """
    if not discrete_values:
        return target_value
    
    def extract_float(val):
        # Extract numeric part from string using regex
        match = re.search(r"-?\d+\.?\d*(e-?\d+)?", val)
        if match:
            return float(match.group())
        else:
            raise ValueError(f"Cannot convert '{val}' to float")
    
    try:
        # Convert discrete values to floats
        discrete_floats = [extract_float(val) for val in discrete_values]
        target_float = float(target_value)
        
        # Find the closest value
        closest_value = min(discrete_floats, key=lambda x: abs(x - target_float))
        
        # Return the original string from the discrete_values list
        closest_index = discrete_floats.index(closest_value)
        return discrete_values[closest_index]
    
    except (ValueError, TypeError) as e:
        logger.warning(f"Error finding closest discrete value: {e}")
        return target_value


def generate_presets_from_timbre_ranges(num_presets_per_timbre=5000):
    """
    Generate presets by sampling random values from timbre ranges.
    For discrete parameters, find the closest discrete value.
    """
    try:
        # Get all timbre range files
        timbre_files = list(TIMBRE_RANGES_DIR.glob("*.json"))
        logger.info(f"Found {len(timbre_files)} timbre range files: {[f.name for f in timbre_files]}")
        
        if not timbre_files:
            logger.error(f"No timbre range files found in {TIMBRE_RANGES_DIR}")
            return False
        
        # Create output directory
        PRESETS_DIR.mkdir(parents=True, exist_ok=True)
        
        all_presets = []
        
        for timbre_file in timbre_files:
            timbre_name = timbre_file.stem  # filename without extension
            
            # Determine number of presets based on timbre name
            if "random" in timbre_name.lower():
                presets_to_generate = 10000
                logger.info(f"Processing random timbre: {timbre_name} - generating {presets_to_generate} presets")
            else:
                presets_to_generate = num_presets_per_timbre
                logger.info(f"Processing timbre: {timbre_name} - generating {presets_to_generate} presets")
            
            # Load timbre ranges (array format)
            with open(timbre_file, "r", encoding="utf-8") as f:
                timbre_ranges_array = json.load(f)
            
            logger.info(f"Loaded {len(timbre_ranges_array)} parameter ranges for {timbre_name}")
            
            # Generate presets for this timbre
            for preset_idx in range(presets_to_generate):
                preset = {
                    "timbre": timbre_name,
                    "preset_id": f"{timbre_name}_{preset_idx:05d}"  # Changed to 5 digits for 10000+ presets
                }
                
                # Generate values for each parameter
                for param_obj in timbre_ranges_array:
                    param_name = param_obj.get("name")
                    min_val = param_obj.get("min")
                    max_val = param_obj.get("max")
                    is_discrete = param_obj.get("discrete", False)
                    
                    if not param_name or min_val is None or max_val is None:
                        logger.warning(f"Invalid parameter data in {timbre_name}: {param_obj}")
                        continue
                    
                    # Generate random value in range
                    random_value = random.uniform(min_val, max_val)
                    
                    # Check if parameter is discrete (using the discrete flag from the file)
                    if is_discrete:
                        # Load discrete values and find closest
                        discrete_values = load_discrete_values(param_name)
                        if discrete_values:
                            final_value = find_closest_discrete_value(random_value, discrete_values)
                            logger.debug(f"Discrete parameter '{param_name}': {random_value:.3f} → {final_value}")
                        else:
                            final_value = random_value
                            logger.warning(f"No discrete values found for '{param_name}', using continuous value")
                    else:
                        final_value = random_value
                    
                    # Add parameter directly to preset (flattened format)
                    preset[param_name] = final_value
                
                all_presets.append(preset)
                
                if (preset_idx + 1) % 1000 == 0:
                    logger.info(f"Generated {preset_idx + 1}/{presets_to_generate} presets for {timbre_name}")
        
        # Save all presets to JSONL file
        output_file = PRESETS_DIR / "generated_presets.jsonl"
        
        with open(output_file, "w", encoding="utf-8") as f:
            for preset in all_presets:
                f.write(json.dumps(preset, ensure_ascii=False) + "\n")
        
        logger.info(f"✅ Generated {len(all_presets)} total presets")
        logger.info(f"✅ Saved presets to {output_file}")
        logger.info(f"Breakdown by timbre:")
        
        # Show breakdown by timbre
        timbre_counts = {}
        for preset in all_presets:
            timbre = preset["timbre"]
            timbre_counts[timbre] = timbre_counts.get(timbre, 0) + 1
        
        for timbre, count in timbre_counts.items():
            logger.info(f"  - {timbre}: {count} presets")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Error generating presets: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        return False

import json
import random
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def generate_single_preset_from_timbre(timbre_name, preset_id=None):
    """
    Generate a single preset from a specific timbre range file.
    Useful for testing or generating individual presets.
    """
    try:
        timbre_file = TIMBRE_RANGES_DIR / f"{timbre_name}.json"
        
        if not timbre_file.exists():
            logger.error(f"Timbre file not found: {timbre_file}")
            return None
        
        # Load timbre ranges (array format)
        with open(timbre_file, "r", encoding="utf-8") as f:
            timbre_ranges_array = json.load(f)
        
        preset = {
            "timbre": timbre_name,
            "preset_id": preset_id or f"{timbre_name}_single"
        }
        
        # Generate values for each parameter
        for param_obj in timbre_ranges_array:
            param_name = param_obj.get("name")
            min_val = param_obj.get("min")
            max_val = param_obj.get("max")
            is_discrete = param_obj.get("discrete", False)
            
            if not param_name or min_val is None or max_val is None:
                continue
            
            # Generate random value in range
            random_value = random.uniform(min_val, max_val)
            
            # If parameter is discrete, find closest discrete value
            if is_discrete:
                discrete_values = load_discrete_values(param_name)  # You must define this function
                if discrete_values:
                    final_value = find_closest_discrete_value(random_value, discrete_values)
                else:
                    final_value = random_value
            else:
                final_value = random_value
            
            # Add parameter directly to preset (flattened format)
            preset[param_name] = final_value
        
        logger.info(f"Generated single preset for {timbre_name} with {len(preset) - 2} parameters")  # -2 for timbre and preset_id
        
        # Save the preset to a JSONL file
        output_file = PRESETS_DIR / "generated_presets.jsonl"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(json.dumps(preset, ensure_ascii=False) + "\n")
        
        return preset  # Return the generated preset
        
    except Exception as e:
        logger.error(f"Error generating single preset for {timbre_name}: {e}")
        return None
