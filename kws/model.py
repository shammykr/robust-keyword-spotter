"""Compact CNN keyword classifier and the end-to-end waveform model."""

import torch
import torch.nn as nn

from . import config as C
from .frontend import MFCCFrontEnd


def conv_bn(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class CompactCNN(nn.Module):
    """~280K parameters. Input: (B, 1, n_mfcc, frames)."""

    def __init__(self, num_classes: int = C.NUM_CLASSES):
        super().__init__()
        self.input_norm = nn.BatchNorm2d(1)
        self.features = nn.Sequential(
            conv_bn(1, 32),
            conv_bn(32, 64, stride=2),
            conv_bn(64, 64),
            conv_bn(64, 128, stride=2),
            conv_bn(128, 128),
            nn.AdaptiveAvgPool2d(1),
        )
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(self.input_norm(x)).flatten(1)
        return self.classifier(self.dropout(x))


class KeywordSpotter(nn.Module):
    """Raw 1 s waveform (B, 16000) -> class logits (B, num_classes)."""

    def __init__(self, num_classes: int = C.NUM_CLASSES):
        super().__init__()
        self.frontend = MFCCFrontEnd()
        self.cnn = CompactCNN(num_classes)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.cnn(self.frontend(wav))


def load_checkpoint(path: str, device: str = "cpu") -> KeywordSpotter:
    model = KeywordSpotter()
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model"])
    return model.to(device).eval()
