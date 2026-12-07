"""PaperEdgeNet: tiny native-strip physical-boundary model.

Input is one RGB strip sampled at native resolution perpendicular to a candidate edge.  The heads
are deliberately separated: where the boundary is, whether it is physical, and whether the strip
contains enough evidence to know.
"""
import torch
from torch import nn

import paper_edge_dataset as data


def conv(inputs, outputs, stride=2):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(outputs), nn.ReLU(inplace=True))


class Block(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation,
                      groups=channels, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False), nn.BatchNorm2d(channels))

    def forward(self, x):
        return torch.relu(x + self.body(x))


class PaperEdgeNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.stem = nn.Sequential(conv(3, width // 2), conv(width // 2, width))
        self.blocks = nn.Sequential(Block(width, 1), Block(width, 2), Block(width, 3))
        self.offset_head = nn.Linear(width * 2, len(data.OFFSETS))
        self.edge_head = nn.Linear(width * 2, 1)
        self.valid_head = nn.Linear(width * 2, 1)

    def forward(self, x):
        """x: RGB strip in [0,1]. Return offset logits, physical-edge probability, validity probability."""
        feat = self.blocks(self.stem((x - 0.5) * 4.0))
        pooled = torch.cat([feat.mean(dim=(2, 3)), feat.amax(dim=(2, 3))], dim=1)
        return (self.offset_head(pooled), torch.sigmoid(self.edge_head(pooled)),
                torch.sigmoid(self.valid_head(pooled)))
