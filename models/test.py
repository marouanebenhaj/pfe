from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# --- Your modules (assuming these are in the same directory structure) ---
from models.models import build_model, get_param_order
from data_pipeline.config.file_paths import TEST_EVAL_DIR, BASE_DIR

# --- Reuse functions from train.py for consistency ---
# We now import the specific collate functions for CNN and AST
from models.train import (
    MelPitchParamDataset, 
    evaluate, 
    collate_pad_time_cnn, 
    collate_pad_time_ast
)

# Define paths for the test set and the checkpoint directory
TEST_SET_PATH = Path(TEST_EVAL_DIR) / "test_norm.jsonl"
CHECKPOINTS_DIR = Path(BASE_DIR) / "checkpoints"

class Tester:
    """
    Encapsulates the model testing and evaluation logic.
    """
    def __init__(self, model, test_loader, device, param_order):
        """
        Initializes the tester with the model and data loader.
        
        Args:
            model (nn.Module): The model to be tested.
            test_loader (DataLoader): The DataLoader for the test dataset.
            device (torch.device): The device (CPU or CUDA) to run the test on.
            param_order (List[str]): The canonical order of synthesizer parameters.
        """
        self.model = model
        self.test_loader = test_loader
        self.device = device
        self.param_order = param_order

    def test_model(self):
        """
        Performs the evaluation and prints the results.
        """
        print("Running evaluation on test set...")
        test_metrics = evaluate(self.model, self.test_loader, self.device, self.param_order)
        
        # Print the final results
        print("-" * 30)
        print("Final Test Results")
        print("-" * 30)
        
        # Print overall MAE
        overall_mae = test_metrics["mae"]
        print(f"Overall MAE: {overall_mae:.4f}")
        
        # Print per-parameter MAE
        print("\nPer-Parameter MAE:")
        for key, value in test_metrics.items():
            if key.startswith("mae/"):
                print(f"  {key.split('/')[1]}: {value:.4f}")

        print("-" * 30)
        print("Test phase completed.")

def main():
    """
    Main function to set up and run the testing process.
    """
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Get the canonical parameter order
    param_order = get_param_order()
    
    # Select the correct collate function based on the model name
    # The new logic correctly handles both AST and ConvNeXt models
    if "ast" in args.model_name.lower() or "convnext" in args.model_name.lower():
        collate_fn = collate_pad_time_ast
    else:
        collate_fn = collate_pad_time_cnn

    # Define the path to the best model checkpoint based on the model name
    checkpoint_path = CHECKPOINTS_DIR / f"best_{args.model_name}.pt"
    if not checkpoint_path.exists():
        print(f"Error: Model checkpoint '{checkpoint_path.name}' not found at {checkpoint_path}. Please train a model first.")
        return

    # Load the model's state from the checkpoint
    print(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Build a new model instance and load the saved state dict
    model = build_model(name=args.model_name)
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device)

    # Prepare the test dataset and dataloader
    print(f"Loading test dataset from {TEST_SET_PATH}...")
    try:
        test_ds = MelPitchParamDataset(TEST_SET_PATH, param_order)
        test_loader = DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn
        )
    except RuntimeError as e:
        print(f"Error loading test dataset: {e}")
        return

    # Instantiate the Tester class and run the test
    tester = Tester(model, test_loader, device, param_order)
    tester.test_model()

def parse_args():
    p = argparse.ArgumentParser(description="Test a trained model on a held-out test set.")
    p.add_argument("--batch_size", type=int, default=4, help="Batch size for testing.")
    p.add_argument("--num_workers", type=int, default=2, help="Number of data loader workers.")
    p.add_argument("--model_name", type=str, default="baseline-small", help="The name of the model to test.")
    return p.parse_args()

if __name__ == "__main__":
    main()
