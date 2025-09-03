"""
Streamlit app for visualizing the top activating images for each SAE feature.

This app loads the actmax results and displays the top images for each feature,
allowing users to interactively explore what visual patterns each feature has learned.
"""

import streamlit as st
import numpy as np
import torch
from PIL import Image
import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from torchvision.datasets import ImageNet
from torchvision import transforms
import sys
import pickle
import cv2
import glob
import re

# Add experiment directory to path
sys.path.append(str(Path(__file__).parent / "experiment"))


def scan_actmax_directory(actmax_dir="actmax"):
    """Scan the actmax directory for available result files."""
    if not os.path.exists(actmax_dir):
        return []

    # Look for .npy files with the expected pattern
    pattern = os.path.join(actmax_dir, "actmax_samples_*.npy")
    files = glob.glob(pattern)

    results = []
    for file_path in files:
        filename = os.path.basename(file_path)
        # Parse filename to extract parameters
        parsed = parse_actmax_filename(filename)
        if parsed:
            # Check if corresponding spatial and num_activated files exist
            base_path = file_path[:-4]  # Remove .npy
            spatial_path = f"{base_path}_spatial.pt"
            num_activated_path = f"{base_path}_num_activated.pt"

            parsed.update(
                {
                    "main_path": file_path,
                    "spatial_path": (
                        spatial_path if os.path.exists(spatial_path) else None
                    ),
                    "num_activated_path": (
                        num_activated_path
                        if os.path.exists(num_activated_path)
                        else None
                    ),
                    "display_name": create_display_name(parsed),
                }
            )
            results.append(parsed)

    return sorted(results, key=lambda x: x["display_name"])


def parse_actmax_filename(filename):
    """Parse actmax filename to extract parameters."""
    # Pattern: actmax_samples_{k/q}_{latents}_{top_k}_{batch_id}_{top_k_samples}_{split}.npy
    pattern = r"actmax_samples_([kq])_(\d+)_(\d+)_(\d+)_(\d+)_(\w+)\.npy"
    match = re.match(pattern, filename)

    if match:
        key_type, latents, top_k, batch_id, top_k_samples, split = match.groups()
        return {
            "key_type": key_type,
            "latents": int(latents),
            "top_k": int(top_k),
            "batch_id": int(batch_id),
            "top_k_samples": int(top_k_samples),
            "split": split,
            "filename": filename,
        }
    return None


def create_display_name(parsed):
    """Create a human-readable display name for the dropdown."""
    key_name = "Key" if parsed["key_type"] == "k" else "Query"
    return f"{key_name} | {parsed['latents']} features | top-k {parsed['top_k']} | {parsed['top_k_samples']} samples | {parsed['split']}"


# Page configuration
st.set_page_config(
    page_title="SAE Feature Visualization",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_actmax_results(results_path):
    """Load the actmax results matrix."""
    if not os.path.exists(results_path):
        return None
    return np.load(results_path)


@st.cache_data
def load_spatial_activations(spatial_path):
    """Load the spatial activation maps."""
    if not os.path.exists(spatial_path):
        return None
    # Try loading as PyTorch tensor first (new .pt format)
    if spatial_path.endswith(".pt"):
        import torch

        tensor = torch.load(spatial_path, map_location="cpu")
        return tensor.numpy()
    # Try loading as numpy array (intermediate format)
    elif spatial_path.endswith(".npy"):
        return np.load(spatial_path)
    # Fall back to pickle format (old dict format)
    else:
        with open(spatial_path, "rb") as f:
            return pickle.load(f)


@st.cache_data
def load_num_activated(num_activated_path):
    """Load the activation frequency for each feature across the dataset."""
    if not os.path.exists(num_activated_path):
        return None
    import torch

    return torch.load(num_activated_path, map_location="cpu").numpy()


@st.cache_data
def load_imagenet_dataset(dataset_path, split="val"):
    """Load ImageNet dataset for image retrieval."""
    try:
        # Use minimal transform to preserve image quality
        transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
            ]
        )

        dataset = ImageNet(
            dataset_path, split=split, transform=None
        )  # No transform for display
        return dataset
    except Exception as e:
        st.error(f"Failed to load ImageNet dataset: {e}")
        return None


def tensor_to_pil(tensor):
    """Convert tensor to PIL image."""
    if tensor.dim() == 3:
        # Denormalize if needed (assuming ImageNet normalization)
        tensor = tensor.clamp(0, 1)
        tensor = (tensor * 255).byte()
        return Image.fromarray(tensor.permute(1, 2, 0).numpy())
    return tensor


def get_image_by_id(dataset, image_id):
    """Get an image from the dataset by its ID."""
    try:
        image, label = dataset[image_id]
        if isinstance(image, torch.Tensor):
            image = tensor_to_pil(image)
        return image, label
    except Exception as e:
        st.error(f"Failed to load image {image_id}: {e}")
        return None, None


def create_heatmap_overlay(image, activation_map, alpha=0.4):
    """Create a heatmap overlay on the image."""
    # Resize image to 224x224
    image_resized = image.resize((224, 224), Image.LANCZOS)
    img_array = np.array(image_resized)

    # Resize activation map to 224x224 to match image
    activation_resized = cv2.resize(
        activation_map, (224, 224), interpolation=cv2.INTER_NEAREST
    )

    # Normalize activation map to [0, 1]
    activation_norm = (activation_resized - activation_resized.min()) / (
        activation_resized.max() - activation_resized.min() + 1e-8
    )

    # Create heatmap using colormap
    heatmap = cm.hot(activation_norm)[:, :, :3]  # Remove alpha channel
    heatmap = (heatmap * 255).astype(np.uint8)

    # Blend image and heatmap
    overlay = cv2.addWeighted(img_array, 1 - alpha, heatmap, alpha, 0)

    return Image.fromarray(overlay)


def display_feature_images(
    dataset,
    actmax_matrix,
    spatial_activations,
    feature_id,
    num_images=10,
    show_heatmap=True,
):
    """Display the top images for a specific feature."""
    if actmax_matrix is None or dataset is None:
        st.error("Dataset or actmax results not loaded.")
        return

    if feature_id >= actmax_matrix.shape[0]:
        st.error(
            f"Feature {feature_id} not found. Max feature ID: {actmax_matrix.shape[0] - 1}"
        )
        return

    # Get top image IDs for this feature
    top_image_ids = actmax_matrix[feature_id, :num_images]

    # Filter out invalid image IDs (-1 indicates no valid sample)
    valid_image_ids = [img_id for img_id in top_image_ids if img_id >= 0]

    if not valid_image_ids:
        st.warning(f"No valid images found for feature {feature_id}")
        return

    st.subheader(f"Top {len(valid_image_ids)} images for Feature {feature_id}")

    # Add toggle for heatmap display
    col_toggle, col_info = st.columns([1, 3])
    with col_toggle:
        show_heatmap = st.checkbox("Show Activation Heatmap", value=show_heatmap)
    with col_info:
        # Check if spatial data is available for this feature
        spatial_available = False
        if spatial_activations is not None:
            if isinstance(spatial_activations, dict):
                spatial_available = feature_id in spatial_activations
            else:
                # New tensor format
                spatial_available = (
                    hasattr(spatial_activations, "shape")
                    and feature_id < spatial_activations.shape[0]
                )

        if spatial_available:
            st.info("🔥 Spatial activation data available")
        else:
            st.warning("⚠️ No spatial activation data - showing images only")

    # Create columns for image display
    cols_per_row = 5
    rows = (len(valid_image_ids) + cols_per_row - 1) // cols_per_row

    for row in range(rows):
        cols = st.columns(cols_per_row)

        for col_idx in range(cols_per_row):
            img_idx = row * cols_per_row + col_idx

            if img_idx < len(valid_image_ids):
                image_id = valid_image_ids[img_idx]

                # Skip if image_id is still -1 (extra safety check)
                if image_id < 0:
                    continue

                with cols[col_idx]:
                    # Load and display image
                    image, label = get_image_by_id(dataset, int(image_id))

                    if image is not None:
                        # Check if we can display heatmap
                        can_show_heatmap = False
                        spatial_map = None

                        if show_heatmap and spatial_activations is not None:
                            # Handle both old dict format and new tensor format
                            if isinstance(spatial_activations, dict):
                                # Old dictionary format
                                if (
                                    feature_id in spatial_activations
                                    and img_idx in spatial_activations[feature_id]
                                ):
                                    spatial_map = spatial_activations[feature_id][
                                        img_idx
                                    ]
                                    can_show_heatmap = True
                            else:
                                # New tensor format (numpy array)
                                if (
                                    hasattr(spatial_activations, "shape")
                                    and feature_id < spatial_activations.shape[0]
                                    and img_idx < spatial_activations.shape[1]
                                ):
                                    spatial_map = spatial_activations[
                                        feature_id, img_idx, :, :
                                    ]
                                    can_show_heatmap = True

                        if can_show_heatmap and spatial_map is not None:
                            # Heatmap overlay
                            overlay = create_heatmap_overlay(
                                image, spatial_map, alpha=0.4
                            )
                            st.image(
                                overlay,
                                caption=f"Activation Heatmap\nMax: {spatial_map.max():.3f}, img idx {image_id}",
                                width="stretch",
                            )
                        else:
                            # Just display the original image at 224x224
                            image_224 = image.resize((224, 224), Image.LANCZOS)
                            st.image(
                                image_224,
                                caption=f"Image {image_id}\nRank {img_idx + 1}",
                                width="stretch",
                            )
                    else:
                        st.error(f"Failed to load image {image_id}")


def main():
    st.title("🔍 SAE Feature Visualization")
    st.markdown("Explore the top activating images for each Sparse Autoencoder feature")

    # Sidebar configuration
    with st.sidebar:
        st.header("Configuration")

        # Dataset path
        dataset_path = st.text_input(
            "ImageNet Dataset Path",
            value="/datasets/ImageNet-complete",
            help="Path to the ImageNet dataset directory",
        )

        # Scan for available actmax files
        available_files = scan_actmax_directory("actmax")

        if not available_files:
            st.error("No actmax result files found in actmax/ directory")
            st.info("Run the actmax analysis first to generate results")
            st.code("uv run python run_actmax_analysis.py")
            return

        # Actmax file selection dropdown
        file_options = [f["display_name"] for f in available_files]
        selected_display_name = st.selectbox(
            "Select Actmax Results",
            options=file_options,
            help="Choose from available actmax result files",
            key="actmax_file_selector",
        )

        # Get the selected file info
        selected_file = next(
            f for f in available_files if f["display_name"] == selected_display_name
        )

        # Check if selection has changed and trigger reload
        if "current_selection" not in st.session_state:
            st.session_state.current_selection = selected_display_name
            st.session_state.data_loaded = False
        elif st.session_state.current_selection != selected_display_name:
            st.cache_data.clear()  # Clear cache when selection changes
            st.session_state.current_selection = selected_display_name
            st.session_state.data_loaded = False

        # Set paths based on selection
        actmax_path = selected_file["main_path"]
        spatial_path = selected_file["spatial_path"]
        num_activated_path = selected_file["num_activated_path"]

        # Display selected file info
        with st.expander("Selected File Details"):
            st.text(f"Main file: {actmax_path}")
            st.text(
                f"Spatial file: {spatial_path if spatial_path else 'Not available'}"
            )
            st.text(
                f"Num activated file: {num_activated_path if num_activated_path else 'Not available'}"
            )
            st.text(f"Key type: {selected_file['key_type'].upper()}")
            st.text(f"Features: {selected_file['latents']}")
            st.text(f"Top-K: {selected_file['top_k']}")
            st.text(f"Samples: {selected_file['top_k_samples']}")
            st.text(f"Split: {selected_file['split']}")

        st.markdown("---")

        # Feature selection
        max_features = selected_file["latents"] - 1  # 0-indexed
        feature_id = st.number_input(
            "Feature ID",
            min_value=0,
            max_value=max_features,
            value=0,
            step=1,
            help=f"Select which feature to visualize (0-{max_features})",
        )

        # Number of images to display
        num_images = st.slider(
            "Number of Images",
            min_value=1,
            max_value=20,
            value=10,
            help="Number of top activating images to display",
        )

        st.markdown("---")

        # Model info
        st.subheader("Model Information")
        attention_type = "Key" if selected_file["key_type"] == "k" else "Query"
        st.text(f"Attention: {attention_type} (head {selected_file['batch_id']})")
        st.text(f"Features: {selected_file['latents']}")
        st.text(f"Top-K SAE: {selected_file['top_k']}")
        st.text(f"Max samples: {selected_file['top_k_samples']}")
        st.text(f"Dataset split: {selected_file['split']}")

    # Initialize session state
    if "data_loaded" not in st.session_state:
        st.session_state.data_loaded = False
        st.session_state.dataset = None
        st.session_state.actmax_matrix = None
        st.session_state.spatial_activations = None

    # Load data
    if not st.session_state.data_loaded:
        with st.spinner("Loading data..."):
            # Load actmax results
            if os.path.exists(actmax_path):
                st.session_state.actmax_matrix = load_actmax_results(actmax_path)
                st.success(
                    f"✅ Loaded actmax results: {st.session_state.actmax_matrix.shape}"
                )
            else:
                st.error(f"❌ Actmax results not found at: {actmax_path}")
                st.info("💡 Run the actmax analysis first to generate results")
                st.code("uv run python run_actmax_analysis.py")
                return

            # Load spatial activations
            if os.path.exists(spatial_path):
                st.session_state.spatial_activations = load_spatial_activations(
                    spatial_path
                )
                # Debug info
                spatial_type = type(st.session_state.spatial_activations)
                if hasattr(st.session_state.spatial_activations, "shape"):
                    spatial_info = f"shape {st.session_state.spatial_activations.shape}"
                elif isinstance(st.session_state.spatial_activations, dict):
                    spatial_info = f"dict with {len(st.session_state.spatial_activations)} features"
                else:
                    spatial_info = "unknown format"
                st.success(
                    f"✅ Loaded spatial activation maps: {spatial_type.__name__} ({spatial_info})"
                )
            else:
                st.warning(f"⚠️ Spatial activations not found at: {spatial_path}")
                st.info("Images will be displayed without heatmaps")
                st.session_state.spatial_activations = None

            # Load number of activated features
            if os.path.exists(num_activated_path):
                st.session_state.num_activated = load_num_activated(num_activated_path)
                st.success(
                    f"✅ Loaded number of activated features: {st.session_state.num_activated.shape}"
                )
            else:
                st.warning(
                    f"⚠️ Number activated features not found at: {num_activated_path}"
                )
                st.info("Feature activation statistics will not be available")
                st.session_state.num_activated = None

            # Load dataset
            if os.path.exists(dataset_path):
                st.session_state.dataset = load_imagenet_dataset(dataset_path)
                if st.session_state.dataset:
                    st.success(
                        f"✅ Loaded ImageNet dataset: {len(st.session_state.dataset)} images"
                    )
                else:
                    st.error("❌ Failed to load ImageNet dataset")
                    return
            else:
                st.error(f"❌ Dataset not found at: {dataset_path}")
                return

            st.session_state.data_loaded = True

    # Main content
    if (
        st.session_state.data_loaded
        and st.session_state.dataset
        and st.session_state.actmax_matrix is not None
    ):
        # Display statistics
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Features", st.session_state.actmax_matrix.shape[0])

        with col2:
            st.metric("Samples per Feature", st.session_state.actmax_matrix.shape[1])

        with col3:
            st.metric("Dataset Size", len(st.session_state.dataset))

        with col4:
            st.metric("Current Feature", feature_id)

        st.markdown("---")

        # Display images for selected feature
        display_feature_images(
            st.session_state.dataset,
            st.session_state.actmax_matrix,
            st.session_state.spatial_activations,
            feature_id,
            num_images,
        )

        # Feature statistics
        with st.expander("📊 Feature Statistics"):
            valid_samples = np.sum(st.session_state.actmax_matrix[feature_id] >= 0)
            st.write(f"**Valid samples for Feature {feature_id}:** {valid_samples}")

            if valid_samples > 0:
                image_ids = st.session_state.actmax_matrix[feature_id][
                    st.session_state.actmax_matrix[feature_id] >= 0
                ]
                st.write(f"**Image ID range:** {image_ids.min()} - {image_ids.max()}")
                st.write(f"**Image IDs:** {image_ids.tolist()}")

            # Show feature activation frequency statistics if available
            if st.session_state.num_activated is not None:
                st.markdown("---")
                st.subheader("🔥 Feature Activation Frequency")

                # Get the activation frequency for this specific feature
                if feature_id < len(st.session_state.num_activated):
                    activation_frequency = st.session_state.num_activated[feature_id]

                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Times Activated", int(activation_frequency))
                    with col2:
                        # Calculate percentage if we know the dataset size
                        # Estimate dataset size from the maximum image ID in the actmax matrix
                        max_image_id = np.max(
                            st.session_state.actmax_matrix[
                                st.session_state.actmax_matrix >= 0
                            ]
                        )
                        estimated_dataset_size = (
                            max_image_id + 1
                        )  # Image IDs are 0-indexed
                        activation_percentage = (
                            activation_frequency / estimated_dataset_size
                        ) * 100
                        st.metric("Activation Rate", f"{activation_percentage:.2f}%")

                    st.write(
                        f"**Feature {feature_id} was active in {int(activation_frequency)} images across the dataset**"
                    )

                    # Show sparsity context
                    if (
                        activation_frequency < estimated_dataset_size * 0.01
                    ):  # Less than 1%
                        st.info("🔸 **Very sparse feature** - activates rarely")
                    elif (
                        activation_frequency < estimated_dataset_size * 0.05
                    ):  # Less than 5%
                        st.info("🔹 **Sparse feature** - activates occasionally")
                    elif (
                        activation_frequency < estimated_dataset_size * 0.20
                    ):  # Less than 20%
                        st.info("🔷 **Moderately active feature**")
                    else:
                        st.info("🔶 **Frequently active feature**")
                else:
                    st.warning(
                        f"Feature {feature_id} not found in activation frequency data"
                    )

    else:
        # Show loading instructions
        st.info("👆 Configure the paths in the sidebar and click 'Load Data' to begin")

        # Show example command to generate actmax results
        with st.expander("🚀 Generate Actmax Results"):
            st.markdown("If you haven't generated the actmax results yet, run:")
            st.code(
                """
# Generate actmax results
uv run python run_actmax_analysis.py

# Or customize the analysis
uv run python experiment/actmax_samples.py \\
    --sae_path models/q_sae_k_1024_8_0.pth \\
    --dataset_path /datasets/ImageNet-complete \\
    --key k \\
    --head_id 0 \\
    --latents 1024 \\
    --top_k_samples 10 \\
    --output_path actmax/actmax_samples_k_1024_8_0_val.npy
            """
            )


if __name__ == "__main__":
    main()
