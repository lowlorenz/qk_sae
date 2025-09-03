# %%
import numpy as np
import torch
import re
from experiment.actmax_samples import find_actmax_tokens
from experiment.embedder import get_feature_embeddings
from experiment.qk_maximizer import similarity_matrix
import os

sae_path = "models/sae_q_1024_8_0_10.pth"

# extract information from sae path
match = re.match(r"models/sae_([kq])_(\d+)_(\d+)_(\d+)_(\d+).pth", sae_path)
key = match.group(1)
latents = int(match.group(2))
top_k_sae = int(match.group(3))
head_id = int(match.group(4))
layer_id = int(match.group(5))

dataset_path = "/datasets/ImageNet-complete"
embeddings_path = "embeddings/siglip2_so400m_patch16_256_val.pt"
top_k_samples = 20
batch_size = 256
num_workers = 32
split = "val"


# save results
save_path = f"actmax/actmax_samples_{key}_{latents}_{top_k_sae}_{head_id}_{layer_id}_{split}.npy"
spatial_path = f"actmax/actmax_samples_{key}_{latents}_{top_k_sae}_{head_id}_{layer_id}_{split}_spatial.pt"
num_activated_path = f"actmax/actmax_samples_{key}_{latents}_{top_k_sae}_{head_id}_{layer_id}_{split}_num_activated.pt"
feat_embeddings_path = f"actmax/actmax_samples_{key}_{latents}_{top_k_sae}_{head_id}_{layer_id}_{split}_feat_embeddings.pt"

if os.path.exists(save_path):
    image_id_matrix = np.load(save_path)
    spatial_activations = torch.load(spatial_path)
    num_activated = torch.load(num_activated_path)
    feat_embeddings = torch.load(feat_embeddings_path)
else:
    # collect actmax tokens
    image_id_matrix, spatial_activations, num_activated = find_actmax_tokens(
        sae_path,
        dataset_path,
        key,
        head_id,
        latents,
        top_k_sae,
        top_k_samples,
        batch_size,
        num_workers,
        split,
        layer_id,
    )


np.save(save_path, image_id_matrix)
torch.save(spatial_activations, spatial_path)
torch.save(num_activated, num_activated_path)

# get feature embeddings
feat_embeddings = get_feature_embeddings(embeddings_path, save_path)

torch.save(feat_embeddings, feat_embeddings_path)

# run qk maximizer
sim_matrix = similarity_matrix(sae_path, sae_path)

# %%
