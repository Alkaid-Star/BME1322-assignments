"""Models for 28px DermaMNIST. Layer and initialization order follow §4 and the course baseline."""
import torch
from torch import nn


class MLP(nn.Sequential):
    def __init__(self, hidden=256, classes=7):
        layers = [nn.Flatten()]
        for width in (3 * 28 * 28, hidden):
            layers.extend([nn.Linear(width, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True)])
        super().__init__(*layers, nn.Linear(hidden, classes))


class CNN(nn.Module):
    def __init__(self, widths=(48, 96, 192), classes=7):
        super().__init__()
        layers = []
        channels = 3
        for stage, width in enumerate(widths):
            for _ in range(2):
                layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                               nn.BatchNorm2d(width), nn.ReLU(inplace=True)])
                channels = width
            if stage < 2:
                layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(channels, classes)

    def forward(self, x):
        return self.head(self.pool(self.features(x)).flatten(1))


class Encoder(nn.Module):
    def __init__(self, dim, heads, ratio):
        super().__init__()
        self.pre_attn = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * ratio),
                                nn.GELU(), nn.Linear(dim * ratio, dim))

    def forward(self, x, collect):
        q = self.pre_attn(x)
        delta, weights = self.attn(q, q, q, need_weights=collect, average_attn_weights=False)
        x = x + delta
        return x + self.ff(x), weights


class ViT(nn.Module):
    def __init__(self, patch=4, dim=128, depth=4, heads=4, ratio=2, classes=7, position=True):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, (28 // patch)**2 + 1, dim))
        self.blocks = nn.ModuleList(Encoder(dim, heads, ratio) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, classes)
        # Run the same initializers even in the ablation to keep other weights identical.
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)
        if not position:
            self.pos_embed.requires_grad_(False).zero_()

    def forward(self, x, return_attention=False):
        patches = self.patch(x).flatten(2).transpose(1, 2)
        tokens = torch.cat((self.cls.expand(len(x), -1, -1), patches), dim=1) + self.pos_embed
        matrices = []
        for block in self.blocks:
            tokens, weights = block(tokens, return_attention)
            if return_attention:
                matrices.append(weights)  # [batch, head, query, key]
        logits = self.head(self.norm(tokens)[:, 0])
        return (logits, matrices) if return_attention else logits


CONFIG = {
    "mlp": dict(hidden=256, classes=7),
    "cnn": dict(widths=(48, 96, 192), classes=7),
    "vit": dict(patch=4, dim=128, depth=4, heads=4, ratio=2, classes=7, position=True),
}


def build(name, config):
    return {"mlp": MLP, "cnn": CNN, "vit": ViT}[name](**config)
