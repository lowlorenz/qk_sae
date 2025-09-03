import torch
import open_clip
import wandb
from overcomplete.sae import TopKSAE
from experiment.train_sae import train_sae
from experiment.multihead_attention import make_attn_hookable
from torchvision.datasets import ImageNet
from torch.utils.data import DataLoader


def create_qkv_hook():
    def hook(q, k, v):
        hook.activations = {"q": q, "k": k, "v": v}
        return q, k, v

    hook.activations = {}
    return hook


def train_qkv_sae(
    latents=1024,
    top_k=8,
    head_id=4,
    key="q",
    layer_id=-2,
    dataset_path="/datasets/ImageNet-complete",
):
    torch.set_float32_matmul_precision("high")

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-16", pretrained="laion2B_s34B_b88K"
    )
    make_attn_hookable(model.visual.transformer.resblocks[layer_id])
    model = model.to("cuda")
    model.compile()

    hook_fn = create_qkv_hook()
    model.visual.transformer.resblocks[layer_id].attn.register_qkv_hook(hook_fn)

    sae = TopKSAE(64, nb_concepts=latents, top_k=top_k, device="cuda")

    dataset = ImageNet(dataset_path, transform=preprocess)
    dataloader = DataLoader(
        dataset, batch_size=256, shuffle=True, num_workers=32, prefetch_factor=8
    )

    @torch.no_grad()
    @torch.autocast(device_type="cuda", enabled=True)
    def extract_features(batch):
        x, _ = batch
        x = x.to("cuda")
        model.encode_image(x)
        value = hook_fn.activations[key][:, head_id].reshape(-1, 64)
        return value.float()

    optimizer = torch.optim.Adam(sae.parameters(), lr=5e-4)

    def criterion(x, x_hat, pre_codes, codes, dictionary):
        return (x - x_hat).square().mean()

    wandb.init(
        name=f"sae_{key}_{latents}_{top_k}_{head_id}_{layer_id}",
        config={
            "key": key,
            "latents": latents,
            "top_k": top_k,
            "head_id": head_id,
            "layer_id": layer_id,
        },
    )

    train_sae(
        sae,
        dataloader,
        extract_features,
        criterion,
        optimizer,
        nb_epochs=1,
        device="cuda",
    )

    torch.save(
        sae.state_dict(), f"models/sae_{key}_{latents}_{top_k}_{head_id}_{layer_id}.pth"
    )
    wandb.finish()


if __name__ == "__main__":
    layer_id = 10
    for head_id in range(1, 12):
        for key in ["q", "k"]:
            train_qkv_sae(key=key, head_id=head_id, layer_id=layer_id)
