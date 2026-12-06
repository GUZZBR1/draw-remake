"""Small fully convolutional network: tip heatmap plus subcell offset, stride 4."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, groups=channels, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False), nn.BatchNorm2d(channels))

    def forward(self, x):
        return torch.relu(x + self.body(x))


def conv(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, 2, 1, bias=False), nn.BatchNorm2d(outputs),
                         nn.ReLU(inplace=True))


class TipNet(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.stem = nn.Sequential(conv(3, width // 2), conv(width // 2, width))
        self.blocks = nn.Sequential(*[Block(width, d) for d in (1, 1, 2, 3, 2, 1)])
        self.head = nn.Conv2d(width, 4, 1)
        nn.init.constant_(self.head.bias[0], -4.6)

    def forward(self, x):
        """x: BGR in [0, 1]. Returns (tip probability heatmap, offset in cells, contact probability)."""
        y = self.head(self.blocks(self.stem((x - 0.5) * 4.0)))
        return torch.sigmoid(y[:, :1]), torch.sigmoid(y[:, 1:3]), torch.sigmoid(y[:, 3:4])
