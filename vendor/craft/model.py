"""CRAFT network ported from clovaai/CRAFT-pytorch at e332dd8 (MIT)."""

from __future__ import annotations

from collections import namedtuple

import torch
import torch.nn as nn
import torch.nn.functional as functional
import torch.nn.init as init
from torchvision import models


def _init_weights(modules):
    for module in modules:
        if isinstance(module, nn.Conv2d):
            init.xavier_uniform_(module.weight.data)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.BatchNorm2d):
            module.weight.data.fill_(1)
            module.bias.data.zero_()
        elif isinstance(module, nn.Linear):
            module.weight.data.normal_(0, 0.01)
            module.bias.data.zero_()


class VGG16BN(nn.Module):
    def __init__(self):
        super().__init__()
        # The CRAFT checkpoint contains the entire backbone. Passing weights=None
        # prevents torchvision from downloading anything during construction.
        features = models.vgg16_bn(weights=None).features
        self.slice1 = nn.Sequential()
        self.slice2 = nn.Sequential()
        self.slice3 = nn.Sequential()
        self.slice4 = nn.Sequential()
        # Preserve upstream's original VGG feature indices in state-dict keys.
        for index in range(0, 12):
            self.slice1.add_module(str(index), features[index])
        for index in range(12, 19):
            self.slice2.add_module(str(index), features[index])
        for index in range(19, 29):
            self.slice3.add_module(str(index), features[index])
        for index in range(29, 39):
            self.slice4.add_module(str(index), features[index])
        self.slice5 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(512, 1024, kernel_size=3, padding=6, dilation=6),
            nn.Conv2d(1024, 1024, kernel_size=1),
        )
        for layer in (self.slice1, self.slice2, self.slice3, self.slice4, self.slice5):
            _init_weights(layer.modules())

    def forward(self, value):
        value = self.slice1(value)
        relu2_2 = value
        value = self.slice2(value)
        relu3_2 = value
        value = self.slice3(value)
        relu4_3 = value
        value = self.slice4(value)
        relu5_3 = value
        fc7 = self.slice5(value)
        outputs = namedtuple("VggOutputs", ["fc7", "relu5_3", "relu4_3", "relu3_2", "relu2_2"])
        return outputs(fc7, relu5_3, relu4_3, relu3_2, relu2_2)


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, mid_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + mid_channels, mid_channels, kernel_size=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, value):
        return self.conv(value)


class CRAFT(nn.Module):
    def __init__(self):
        super().__init__()
        self.basenet = VGG16BN()
        self.upconv1 = DoubleConv(1024, 512, 256)
        self.upconv2 = DoubleConv(512, 256, 128)
        self.upconv3 = DoubleConv(256, 128, 64)
        self.upconv4 = DoubleConv(128, 64, 32)
        self.conv_cls = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 2, kernel_size=1),
        )
        for layer in (self.upconv1, self.upconv2, self.upconv3, self.upconv4, self.conv_cls):
            _init_weights(layer.modules())

    def forward(self, value):
        sources = self.basenet(value)
        value = self.upconv1(torch.cat([sources[0], sources[1]], dim=1))
        value = functional.interpolate(value, size=sources[2].shape[2:], mode="bilinear", align_corners=False)
        value = self.upconv2(torch.cat([value, sources[2]], dim=1))
        value = functional.interpolate(value, size=sources[3].shape[2:], mode="bilinear", align_corners=False)
        value = self.upconv3(torch.cat([value, sources[3]], dim=1))
        value = functional.interpolate(value, size=sources[4].shape[2:], mode="bilinear", align_corners=False)
        feature = self.upconv4(torch.cat([value, sources[4]], dim=1))
        return self.conv_cls(feature).permute(0, 2, 3, 1), feature
