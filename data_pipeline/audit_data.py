import json
import numpy as np
from pathlib import Path
from collections import defaultdict

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "data_pipeline" / "data" / "splits"
SCALER_PATH = SPLITS_DIR / "split_0" / "param_scalers.json"

def denormalize(val, name, scalers):
    if name not in scalers["parameters"]: return val
    cfg = scalers["parameters"][name]
    return val * (cfg['max'] - cfg['min']) + cfg['min']

def audit():
    print("--- AUDITING DATASET VARIANCE ---")
    
    # 1. Load Scalers
    if not SCALER_PATH.exists():
        print("❌ No scalers found. Run training setup first.")
        return
    with open(SCALER_PATH, 'r') as f:
        scalers = json.load(f)

    # 2. Check Train Split 0
    jsonl_path = SPLITS_DIR / "split_0" / "train_norm.jsonl"
    if not jsonl_path.exists():
        print(f"❌ Not found: {jsonl_path}")
        return

    # 3. Collect Values
    vals = defaultdict(list)
    limit = 1000 # Check first 1000 rows
    
    with open(jsonl_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= limit: break
            data = json.loads(line)
            norm_params = data["normalized_params"]
            
            for k, v in norm_params.items():
                vals[k].append(v)

    # 4. Analyze
    print(f"{'PARAMETER':<30} | {'MIN':<8} | {'MAX':<8} | {'VARIANCE'}")
    print("-" * 65)
    
    frozen_params = []
    
    for k, v_list in vals.items():
        v_arr = np.array(v_list)
        mn = np.min(v_arr)
        mx = np.max(v_arr)
        var = np.var(v_arr)
        
        # Check if frozen (Variance close to 0)
        status = ""
        if var < 0.0001:
            status = "⚠️ FROZEN"
            frozen_params.append(k)
            
        print(f"{k:<30} | {mn:.4f}   | {mx:.4f}   | {var:.6f} {status}")

    print("-" * 65)
    
    if frozen_params:
        print(f"\n❌ CRITICAL ISSUE: The following parameters have ZERO variance:\n{frozen_params}")
        print("The model learned to predict a constant value because the data never changes.")
        
        # Show what the constant value translates to in real seconds
        print("\nConstant Values (Denormalized):")
        for k in frozen_params:
            # Take the first value (since they are all the same)
            const_norm = vals[k][0]
            real_val = denormalize(const_norm, k, scalers)
            print(f"{k:<30}: {real_val:.6f}")
    else:
        print("\n✅ Data looks healthy (Variance > 0).")

if __name__ == "__main__":
    audit()