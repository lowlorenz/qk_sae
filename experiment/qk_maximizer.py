# %%
import torch


def similarity_matrix(q_sae_path, k_sae_path):
    q_dir = torch.load(q_sae_path)["dictionary._weights"].cpu()
    k_dir = torch.load(k_sae_path)["dictionary._weights"].cpu()
    similarity_matrix = q_dir @ k_dir.T
    similarity_matrix = similarity_matrix.cpu()
    similarity_matrix = similarity_matrix.numpy()

    return similarity_matrix


if __name__ == "__main__":

    import torch
    from torch.nn.functional import normalize

    q_sae_path = "models/sae_q_1024_8_0_10.pth"
    k_sae_path = "models/sae_k_1024_8_0_10.pth"

    q_dir = torch.load(q_sae_path)["dictionary._weights"].cpu()
    k_dir = torch.load(k_sae_path)["dictionary._weights"].cpu()

    similarity_matrix = q_dir @ k_dir.T

    q_activated = torch.load("actmax/actmax_samples_q_1024_8_0_10_val_num_activated.pt")
    q_feat_embeddings = normalize(
        torch.load("actmax/actmax_samples_q_1024_8_0_10_val_feat_embeddings.pt").cpu()
    )
    q_spatial_activations = torch.load(
        "actmax/actmax_samples_q_1024_8_0_10_val_spatial.pt"
    )
    q_spatial_activations = q_spatial_activations.sum(dim=(1, 2, 3))

    k_activated = torch.load("actmax/actmax_samples_k_1024_8_0_10_val_num_activated.pt")
    k_feat_embeddings = normalize(
        torch.load("actmax/actmax_samples_k_1024_8_0_10_val_feat_embeddings.pt").cpu()
    )
    k_spatial_activations = torch.load(
        "actmax/actmax_samples_k_1024_8_0_10_val_spatial.pt"
    )
    k_spatial_activations = k_spatial_activations.sum(dim=(1, 2, 3))

    # set similarity to 0 for keys which activate less than 20 times
    similarity_matrix[:, k_activated < 10] = 0
    similarity_matrix[:, k_spatial_activations < 500] = 0

    #
    # top_5_keys = (similarity_matrix).topk(5, dim=-1)
    sorted_sims = similarity_matrix.sort(dim=-1, descending=True)

    # %%ö
    values = []
    threshold_cosine = 0.4

    for id in range(1024):
        if q_activated[id] < 10:
            continue

        if q_spatial_activations[id] < 500:
            continue

        feat_sims = sorted_sims.values[id]
        img_ids = sorted_sims.indices[id].cpu()

        if (feat_sims > threshold_cosine).sum() < 1:
            continue

        k_emb = k_feat_embeddings[img_ids[feat_sims > threshold_cosine]]
        q_emb = q_feat_embeddings[id]

        print("\n\n")
        print(id)
        for i in range(len(k_emb)):

            q_k_sim = q_emb @ k_emb[i].T
            print(f"q-k sim: {q_k_sim}")

        print(img_ids[feat_sims > threshold_cosine])
        print(feat_sims[feat_sims > threshold_cosine])

        # value = top_5_keys.values[id].max()
        # values.append((value, id))
