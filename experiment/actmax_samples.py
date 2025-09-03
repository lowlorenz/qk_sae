"""
Find the actmax tokens for each feature in the SAE on the ImageNet validation set.

This script loads a trained SAE model and processes the ImageNet validation dataset
to find the tokens that maximally activate each feature in the SAE. The results
are saved as an image ID matrix where each row corresponds to a feature and
contains the image IDs of the top activating samples.
"""

import torch
import numpy as np
import open_clip
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
import argparse

from overcomplete.sae import TopKSAE
from torchvision.datasets import ImageNet
from torch.utils.data import DataLoader

# Import from local module
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
from multihead_attention import make_attn_hookable


def create_qkv_hook():
    """Create a hook to capture Q, K, V activations."""

    def hook(q, k, v):
        hook.activations = {"q": q, "k": k, "v": v}
        return q, k, v

    hook.activations = {}
    return hook


class ActMaxTracker:
    """Track the top-k activating samples for each SAE feature with token-level spatial information."""

    def __init__(self, num_features, top_k=10, device="cuda:1"):
        self.num_features = num_features
        self.top_k = top_k
        self.device = device

        self.top_activations = torch.full((num_features, top_k), 0, device=device)
        self.top_image_ids = torch.full(
            (num_features, top_k), -1, dtype=torch.long, device=device
        )
        self.spatial_activations = torch.zeros(
            (num_features, top_k, 14, 14), device=device  # 14x14 for ViT-B/16
        )
        self.num_activated = torch.zeros(num_features, device=device)

    def update(self, max_activations, token_activations, image_ids):
        """
        Update with new batch using topk concatenation.

        Args:
            max_activations: Tensor of shape (batch_size, num_features) - max activation per image per feature
            token_activations: Tensor of shape (batch_size, spatial_h, spatial_w, num_features) - per-token activations
            image_ids: Tensor of image IDs for each image in the batch
        """
        batch_size, num_features = max_activations.shape

        self.num_activated += max_activations.sum(dim=0)

        # Vectorized: concatenate all features at once
        current_vals = self.top_activations  # (num_features, top_k)
        current_ids = self.top_image_ids  # (num_features, top_k)
        new_vals = max_activations.T  # (num_features, batch_size)
        new_ids = image_ids.unsqueeze(0).expand(
            num_features, -1
        )  # (num_features, batch_size)

        # Concat along the last dimension
        all_vals = torch.cat(
            [current_vals, new_vals], dim=1
        )  # (num_features, top_k + batch_size)
        all_ids = torch.cat(
            [current_ids, new_ids], dim=1
        )  # (num_features, top_k + batch_size)

        # Vectorized topk across all features
        top_vals, top_indices = torch.topk(
            all_vals, self.top_k, dim=1, largest=True, sorted=True
        )

        # Update stored values
        self.top_activations = top_vals
        self.top_image_ids = torch.gather(all_ids, 1, top_indices)

        # Update spatial patterns using concat and gather approach
        batch_size, spatial_h, spatial_w, num_features = token_activations.shape

        # Permute token_activations to (num_features, batch_size, spatial_h, spatial_w)
        token_acts_permuted = token_activations.permute(3, 0, 1, 2).to(self.device)

        # Create dummy spatial activations for current top-k (we'll replace the updated ones)
        current_spatial = (
            self.spatial_activations
        )  # (num_features, top_k, spatial_h, spatial_w)

        # Expand token activations to match the concatenation structure
        new_spatial = (
            token_acts_permuted  # (num_features, batch_size, spatial_h, spatial_w)
        )

        # Concatenate current and new spatial activations
        all_spatial = torch.cat(
            [current_spatial, new_spatial], dim=1
        )  # (num_features, top_k + batch_size, spatial_h, spatial_w)

        # Use the same top_indices to gather spatial patterns
        # Expand top_indices to work with spatial dimensions
        gather_indices = top_indices.unsqueeze(-1).unsqueeze(
            -1
        )  # (num_features, top_k, 1, 1)
        gather_indices = gather_indices.expand(
            -1, -1, spatial_h, spatial_w
        )  # (num_features, top_k, spatial_h, spatial_w)

        # Gather the spatial activations corresponding to the top indices
        self.spatial_activations = torch.gather(
            all_spatial, 1, gather_indices
        )  # (num_features, top_k, spatial_h, spatial_w)


def find_actmax_tokens(
    sae_path,
    dataset_path="/datasets/ImageNet-complete",
    key="q",
    head_id=4,
    latents=4096,
    top_k_sae=8,
    top_k_samples=10,
    batch_size=64,
    num_workers=8,
    split="val",
    layer_id=10,
    **kwargs,
):
    """
    Find actmax tokens for each feature in the SAE.

    Args:
        sae_path: Path to the trained SAE model
        dataset_path: Path to ImageNet dataset
        key: Which attention component ("q" or "k")
        head_id: Which attention head to analyze
        latents: Number of SAE latent features
        top_k_sae: Top-k parameter for SAE
        top_k_samples: Number of top samples to keep per feature
        batch_size: Batch size for processing
        num_workers: Number of data loader workers
        split: Dataset split ("val" or "train")
        layer_id: Which layer to analyze

    Returns:
        numpy array of shape (num_features, top_k_samples) with image IDs
    """
    device = "cuda:1" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load the vision model
    print("Loading CLIP model...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-16", pretrained="laion2B_s34B_b88K"
    )
    make_attn_hookable(model.visual.transformer.resblocks[layer_id])
    model = model.to(device)
    model.eval()

    # Set up hooks
    hook_fn = create_qkv_hook()
    model.visual.transformer.resblocks[layer_id].attn.register_qkv_hook(hook_fn)

    # Load the trained SAE
    print(f"Loading SAE from {sae_path}...")
    sae = TopKSAE(64, nb_concepts=latents, top_k=top_k_sae, device=device)
    sae.load_state_dict(torch.load(sae_path, map_location=device))
    sae.eval()

    # Set up dataset
    print(f"Loading ImageNet {split} dataset...")
    dataset = ImageNet(dataset_path, split=split, transform=preprocess)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # Important: don't shuffle for consistent image IDs
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=8,
    )

    # Initialize actmax tracker
    tracker = ActMaxTracker(latents, top_k_samples, device)

    print(f"Processing {len(dataset)} images to find actmax tokens...")

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(
            tqdm(dataloader, desc="Processing batches")
        ):
            images = images.to(device, non_blocking=True)

            # Calculate image IDs for this batch
            batch_start_idx = batch_idx * batch_size
            batch_end_idx = min(batch_start_idx + images.shape[0], len(dataset))
            batch_image_ids = list(range(batch_start_idx, batch_end_idx))

            # Forward pass through CLIP to get activations
            with torch.autocast(
                device_type="cuda" if device.startswith("cuda") else "cpu", enabled=True
            ):
                model.encode_image(images)

                # Extract the specific activations (Q or K from specific head)
                # Keep batch dimension: (batch_size, num_tokens, 64)
                activations = hook_fn.activations[key][
                    :, head_id
                ]  # (batch_size, num_tokens, 64)
                batch_size, num_tokens, feat_dim = activations.shape

                # For ViT-B/16, we expect 14x14 spatial patches + 1 CLS token = 197 tokens
                # Let's reshape to spatial dimensions (excluding CLS token if present)
                # Remove CLS token and reshape to spatial grid
                spatial_tokens = activations[
                    :, 1:, :
                ]  # Remove CLS token, shape: (batch_size, 196, 64)
                spatial_h, spatial_w = 14, 14
                activations_spatial = spatial_tokens.reshape(
                    batch_size, spatial_h, spatial_w, feat_dim
                )
                activations_flat = spatial_tokens.reshape(-1, feat_dim)
                # Pass through SAE to get feature activations
                z_pre, z, x_hat = sae(activations_flat.float())

                # Reshape z back to spatial dimensions
                z_spatial = z.reshape(
                    batch_size, spatial_h, spatial_w, -1
                )  # (batch_size, H, W, num_features)

                # Take max over spatial tokens per image to get one value per image per feature
                z_reshaped_for_max = z_spatial.reshape(
                    batch_size, -1, z_spatial.shape[-1]
                )  # (batch_size, H*W, num_features)
                z_max_per_image, _ = torch.max(
                    z_reshaped_for_max, dim=1
                )  # (batch_size, num_features)

                # Create image ID tensor for each image in the batch
                batch_image_ids_tensor = torch.tensor(batch_image_ids, device=device)

                # Update tracker with max activations and spatial maps
                tracker.update(
                    z_max_per_image,
                    z_spatial,
                    batch_image_ids_tensor,
                )

    print("Getting final results...")
    image_id_matrix = tracker.top_image_ids.cpu().numpy()
    spatial_activations = tracker.spatial_activations.cpu()
    num_activated = tracker.num_activated.cpu()

    return image_id_matrix, spatial_activations, num_activated
