"""
Model builder for Shard. (Owner: Raghad)
4 ImageNet-pretrained architectures, last layer replaced with a 5-class head.
"""
import time
import timm
import torch

# our short name -> timm model name
ARCHS = {
    "resnet18": "resnet18",
    "efficientnet_b0": "efficientnet_b0",
    "mobilenetv3": "mobilenetv3_small_100",
    "convnext_tiny": "convnext_tiny",
}
NUM_CLASSES = 5


def build_model(name, dropout=0.3, pretrained=True):
    if name not in ARCHS:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(ARCHS)}")
    # num_classes=5 removes the 1000-class ImageNet head and adds a new 5-class one
    return timm.create_model(ARCHS[name], pretrained=pretrained,
                             num_classes=NUM_CLASSES, drop_rate=dropout)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    # quick self-test: python src/models.py
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(8, 3, 64, 128).to(device)          # a fake batch of 8 pair images
    for name in ARCHS:
        m = build_model(name).to(device).eval()
        with torch.no_grad():
            t = time.time()
            out = m(x)
            ms = (time.time() - t) * 1000
        print(f"{name:16s} output {tuple(out.shape)}  params {count_params(m)/1e6:5.2f}M  {ms:6.1f} ms/batch")