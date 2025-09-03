#!/usr/bin/env python3
"""
Example script to run actmax token analysis on the trained SAE model.
"""

import sys
from pathlib import Path

# Add the experiment directory to the path
sys.path.append(str(Path(__file__).parent / "experiment"))

from experiment.actmax_samples import find_actmax_tokens
import numpy as np


def run_analysis_for_key(key: str, sae_path: str, dataset_path: str):
    """Run actmax analysis for a specific key (q or k)."""
    # Model configuration (should match the trained model)
    config = {
        "key": key,
        "head_id": 0,
        "latents": 1024,
        "top_k_sae": 8,
        "top_k_samples": 20,
        "batch_size": 256,
        "num_workers": 32,
        "split": "val",
        "layer_id": 10,
    }

    # Find actmax tokens
    image_id_matrix, spatial_activations, num_activated = find_actmax_tokens(
        sae_path=sae_path, dataset_path=dataset_path, **config
    )

    # Save results
    output_file = f"actmax/actmax_samples_{key}_1024_8_0_10_val.npy"
    spatial_file = f"actmax/actmax_samples_{key}_1024_8_0_10_val_spatial.pt"
    num_activated_file = f"actmax/actmax_samples_{key}_1024_8_0_10_val_num_activated.pt"

    np.save(output_file, image_id_matrix)

    # Save spatial activations as PyTorch tensor
    import torch

    torch.save(spatial_activations, spatial_file)
    torch.save(num_activated, num_activated_file)


def main():
    # Configuration for the existing trained model
    dataset_path = "/datasets/ImageNet-complete"  # Update this path as needed

    print("Starting actmax token analysis for both Q and K keys...")

    # Run analysis for both keys
    keys_to_analyze = ["k", "q"]

    for key in keys_to_analyze:
        sae_path = f"models/sae_{key}_1024_8_0_10.pth"
        run_analysis_for_key(key, sae_path, dataset_path)


if __name__ == "__main__":
    main()
