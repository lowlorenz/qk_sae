# %%

import torch
import numpy as np
from typing import Union
from torch.nn.functional import normalize


def get_feature_embeddings(
    embeddings_path: str,
    img_id_matrix_path: str,
    embedding_dim: int = 1152,
) -> torch.Tensor:
    """
    Compute average feature embeddings from image embeddings and activation maximization samples.

    Args:
        embeddings_path: Path to the embeddings tensor file
        img_id_matrix_path: Path to the image ID matrix numpy file
        embedding_dim: Dimension of the embedding vectors

    Returns:
        Feature embeddings tensor of shape (num_features, embedding_dim)
    """
    # Load embeddings and image ID matrix
    embeddings = torch.load(embeddings_path)
    img_id_matrix = np.load(img_id_matrix_path)
    img_id_matrix = torch.from_numpy(img_id_matrix)

    num_features = img_id_matrix.shape[0]
    feat_embeddings = []

    for feat_id in range(num_features):
        img_ids = img_id_matrix[feat_id]
        img_ids = img_ids[img_ids != -1]

        if len(img_ids) == 0:
            feat_embedding = torch.zeros(embedding_dim)
        else:
            feat_embedding = embeddings[img_ids].mean(dim=0)

        feat_embeddings.append(feat_embedding)

    feat_embeddings = torch.stack(feat_embeddings)
    feat_embeddings = normalize(feat_embeddings, dim=1)

    return feat_embeddings
