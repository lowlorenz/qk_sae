import torch
from transformers import SiglipVisionModel, AutoProcessor
from transformers.image_utils import load_image
from torchvision.datasets import ImageNet
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.nn.functional import normalize

torch.set_float32_matmul_precision("high")
# load the model and processor
ckpt = "google/siglip2-so400m-patch16-256"
model = SiglipVisionModel.from_pretrained(ckpt).eval().to("cuda:1")
processor = AutoProcessor.from_pretrained(ckpt).image_processor

ds = ImageNet("/datasets/ImageNet-complete", transform=processor, split="val")
dataloader = DataLoader(ds, batch_size=64, num_workers=16, shuffle=False)

embeddings = []
with (torch.no_grad(),):
    for x, label in tqdm(dataloader, desc="Processing batches"):
        embedding = model(pixel_values=x.pixel_values[0].to("cuda:1"))
        embedding = embedding.pooler_output.cpu()
        embeddings.append(embedding)
embeddings = torch.cat(embeddings, dim=0)
print(embeddings.shape)
embeddings = normalize(embeddings, dim=1)

torch.save(embeddings, "embeddings/siglip2_so400m_patch16_256_val.pt")
