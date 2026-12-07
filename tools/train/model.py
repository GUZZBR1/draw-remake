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


class RoiTipNet(nn.Module):
    """Native-resolution ROI network: Softmax 2D soft-argmax (x, y) + separate binary presence + contact."""

    def __init__(self, width=48, in_channels=3):
        super().__init__()
        self.stem = nn.Sequential(conv(in_channels, width // 2), conv(width // 2, width))
        self.blocks = nn.Sequential(*[Block(width, d) for d in (1, 1, 2, 3, 2, 1)])
        self.loc_head = nn.Conv2d(width, 1, 1)
        self.pres_head = nn.Linear(width * 2, 1)
        self.cont_head = nn.Linear(width, 1)

    def forward(self, x):
        """x: BGR (or stacked BGR frames) in [0, 1]. Returns (xy [B,2] in [0,1], presence [B,1], contact [B,1])."""
        feat = self.blocks(self.stem((x - 0.5) * 4.0))
        b, _, h, w = feat.shape
        attn = torch.softmax(self.loc_head(feat).reshape(b, -1), dim=-1).reshape(b, 1, h, w)
        xs = torch.linspace(0.5 / w, 1.0 - 0.5 / w, w, device=x.device).reshape(1, 1, 1, w)
        ys = torch.linspace(0.5 / h, 1.0 - 0.5 / h, h, device=x.device).reshape(1, 1, h, 1)
        xy = torch.stack([(attn * xs).sum(dim=(2, 3)).squeeze(1), (attn * ys).sum(dim=(2, 3)).squeeze(1)], dim=1)
        pres = torch.sigmoid(self.pres_head(torch.cat([feat.mean(dim=(2, 3)), feat.amax(dim=(2, 3))], dim=1)))
        cont = torch.sigmoid(self.cont_head((feat * attn).sum(dim=(2, 3))))
        return xy, pres, cont
