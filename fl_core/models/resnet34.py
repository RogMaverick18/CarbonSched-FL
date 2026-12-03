"""
ResNet-34 with Ordered Dropout for CIFAR-10.

Adapted for 32×32 inputs (standard CIFAR modification).
Architecture: 4 residual stages with [64, 128, 256, 512] base channels,
each with [3, 4, 6, 3] BasicBlocks (unlike ResNet-18 which uses [2, 2, 2, 2]).
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from fl_core.models.ordered_dropout import (
    OrderedDropoutConv2d,
    OrderedDropoutBatchNorm2d,
    OrderedDropoutLinear,
    _active_channels,
)

# Reuse the BasicBlock from resnet
from fl_core.models.resnet import BasicBlock


class ResNet34OrderedDropout(nn.Module):
    """ResNet-34 adapted for CIFAR-10 with ordered dropout at every layer.

    Parameters
    ----------
    num_classes : int
        Number of output classes (default 10 for CIFAR-10).
    base_channels : list[int]
        Channel counts for the 4 residual stages.
    """

    def __init__(
        self,
        num_classes: int = 10,
        base_channels: List[int] | None = None,
    ):
        super().__init__()
        if base_channels is None:
            base_channels = [64, 128, 256, 512]

        self.base_channels = base_channels
        self.num_classes = num_classes

        # ── Initial conv (CIFAR variant: 3×3, stride 1, no maxpool) ──
        self.conv1 = OrderedDropoutConv2d(
            3, base_channels[0], kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = OrderedDropoutBatchNorm2d(base_channels[0])

        # ── 4 residual stages (ResNet-34 blocks: [3, 4, 6, 3]) ──
        self.layer1 = self._make_layer(
            base_channels[0], base_channels[0], blocks=3, stride=1
        )
        self.layer2 = self._make_layer(
            base_channels[0], base_channels[1], blocks=4, stride=2
        )
        self.layer3 = self._make_layer(
            base_channels[1], base_channels[2], blocks=6, stride=2
        )
        self.layer4 = self._make_layer(
            base_channels[2], base_channels[3], blocks=3, stride=2
        )

        # ── Classifier head ──
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = OrderedDropoutLinear(base_channels[3], num_classes)

        # ── Weight initialisation ──
        self._initialize_weights()

    def _make_layer(
        self, in_planes: int, planes: int, blocks: int, stride: int
    ) -> nn.ModuleList:
        """Build a residual stage as a ModuleList (not Sequential) so we
        can pass ``width_ratio`` through each block."""
        downsample = None
        if stride != 1 or in_planes != planes:
            downsample = nn.ModuleList([
                OrderedDropoutConv2d(
                    in_planes, planes, kernel_size=1, stride=stride, bias=False
                ),
                OrderedDropoutBatchNorm2d(planes),
            ])

        layers: list[BasicBlock] = []
        layers.append(BasicBlock(in_planes, planes, stride, downsample))
        for _ in range(1, blocks):
            layers.append(BasicBlock(planes, planes))
        return nn.ModuleList(layers)

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, OrderedDropoutConv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, OrderedDropoutBatchNorm2d):
                for bn in m.bns.values():
                    if bn.weight is not None:
                        nn.init.constant_(bn.weight, 1.0)
                    if bn.bias is not None:
                        nn.init.constant_(bn.bias, 0.0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, OrderedDropoutLinear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def _forward_stage(
        self,
        stage: nn.ModuleList,
        x: torch.Tensor,
        width_ratio: float,
        in_width_ratio: float,
    ) -> torch.Tensor:
        for i, block in enumerate(stage):
            iwr = in_width_ratio if i == 0 else width_ratio
            x = block(x, width_ratio=width_ratio, in_width_ratio=iwr)
        return x

    def forward(self, x: torch.Tensor, width_ratio: float = 1.0) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, 3, 32, 32) — CIFAR-10 images
        width_ratio : fraction of channels to activate
        """
        # Initial conv — input channels are always 3
        out = self.conv1(x, width_ratio=width_ratio, in_width_ratio=1.0)
        out = self.bn1(out, width_ratio=width_ratio)
        out = F.relu(out, inplace=True)

        # Residual stages
        out = self._forward_stage(self.layer1, out, width_ratio, width_ratio)
        out = self._forward_stage(self.layer2, out, width_ratio, width_ratio)
        out = self._forward_stage(self.layer3, out, width_ratio, width_ratio)
        out = self._forward_stage(self.layer4, out, width_ratio, width_ratio)

        out = self.avgpool(out)
        out = torch.flatten(out, 1)

        # FC head
        out = self.fc(out, width_ratio=width_ratio, out_is_classes=True)
        return out


def resnet34_cifar10(num_classes: int = 10) -> ResNet34OrderedDropout:
    """Convenience constructor."""
    return ResNet34OrderedDropout(num_classes=num_classes)
