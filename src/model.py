import torch
import torch.nn as nn
from torchvision.ops import deform_conv2d

class DeformableConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.offset_conv = nn.Conv2d(in_channels, 2 * kernel_size * kernel_size,
                                     kernel_size=kernel_size, padding=padding)
        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels, kernel_size, kernel_size))
        nn.init.kaiming_uniform_(self.weight)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.padding = padding

    def forward(self, x):
        offset = self.offset_conv(x)
        out = deform_conv2d(x, offset, self.weight, padding=self.padding)
        return self.relu(self.bn(out))

class TransformerEncoderBlock(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        mlp_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim), nn.Dropout(dropout),
        )
    def forward(self, x):
        x = x + self.attn(*([self.norm1(x)] * 3))[0]
        return x + self.mlp(self.norm2(x))

class CascadeStage(nn.Module):
    def __init__(self, in_channels, out_channels, embed_dim, num_heads=4):
        super().__init__()
        self.deform = DeformableConvBlock(in_channels, out_channels)
        self.pool = nn.AdaptiveAvgPool2d((14, 14))
        self.proj = nn.Linear(out_channels, embed_dim)
        self.transformer = TransformerEncoderBlock(embed_dim, num_heads)

    def forward(self, x):
        x = self.pool(self.deform(x))
        B, C, H, W = x.shape
        x = self.proj(x.flatten(2).transpose(1, 2))
        return self.transformer(x)

class CaDTNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, embed_dim=256):
        super().__init__()
        self.embed_dim = embed_dim
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.stage1 = CascadeStage(64, 128, embed_dim, num_heads=4)
        self.stage2_deform = DeformableConvBlock(embed_dim, embed_dim)
        self.stage2_pool = nn.AdaptiveAvgPool2d((14, 14))
        self.stage2_transformer = TransformerEncoderBlock(embed_dim, num_heads=8)
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim), nn.GELU(), nn.Dropout(0.3)
        )
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 128), nn.GELU(), nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        f1 = self.stage1(x)
        c1 = f1.mean(1)
        B, N, D = f1.shape
        spatial = f1.transpose(1, 2).reshape(B, D, 14, 14)
        s2 = self.stage2_pool(self.stage2_deform(spatial))
        s2_flat = s2.flatten(2).transpose(1, 2)
        f2 = self.stage2_transformer(s2_flat)
        c2 = f2.mean(1)
        fused = self.fusion(torch.cat([c1, c2], dim=-1))
        return self.head(fused)
