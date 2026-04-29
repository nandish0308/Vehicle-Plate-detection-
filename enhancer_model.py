import torch
import torch.nn as nn

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc  = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction)),
            nn.ReLU(True),
            nn.Linear(max(1, channels // reduction), channels),
            nn.Sigmoid()
        )
    def forward(self, x):
        w = self.avg(x).squeeze(-1).squeeze(-1)
        w = self.fc(w).unsqueeze(-1).unsqueeze(-1)
        return x * w

class ResCABlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(channels, channels, 3, padding=1),
            ChannelAttention(channels)
        )
    def forward(self, x):
        return x + self.body(x)

class PlateEnhancer(nn.Module):
    """
    Input : [B, 1, 32, 128]
    Output: [B, 1, 64, 256]  (2× super-resolved + deblurred)
    Then typically bilinear-downsampled back to 32×128 for the CRNN.
    """
    def __init__(self, channels=32, n_blocks=6):
        super().__init__()
        self.head = nn.Conv2d(1, channels, 3, padding=1)
        self.body = nn.Sequential(*[ResCABlock(channels) for _ in range(n_blocks)])
        self.upsample = nn.Sequential(
            nn.Conv2d(channels, channels * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.ReLU(True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(True),
        )
        self.tail = nn.Conv2d(channels, 1, 3, padding=1)

    def forward(self, x):
        feat = self.head(x)
        feat = feat + self.body(feat)
        feat = self.upsample(feat)
        return torch.sigmoid(self.tail(feat))
