"""
ResNet-18 with Ordered Dropout for CIFAR-10.

Adapted for 32×32 inputs (standard CIFAR modification: initial conv uses
3×3/stride-1 instead of 7×7/stride-2, no maxpool).  All conv layers use
OrderedDropoutConv2d so the network width can be dynamically adjusted via
a runtime ``width_ratio``.  Batch normalization is enabled by default —
this is CAMA's best-performing variant ("BN True").

Architecture: 4 residual stages with [64, 128, 256, 512] base channels,
each with 2 BasicBlocks.  Final: AdaptiveAvgPool → Linear(512→10).
"""

from __future__ import annotations

from typing import List, Optional, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

from fl_core.models.ordered_dropout import (
    OrderedDropoutConv2d,
    OrderedDropoutBatchNorm2d,
    OrderedDropoutLinear,
    _active_channels,
)


# ═══════════════════════════════════════════════════════════════════════════
#  BasicBlock with ordered dropout
# ═══════════════════════════════════════════════════════════════════════════

class BasicBlock(nn.Module):
    """ResNet BasicBlock with ordered-dropout conv layers."""

    expansion: int = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.conv1 = OrderedDropoutConv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = OrderedDropoutBatchNorm2d(planes)
        self.conv2 = OrderedDropoutConv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = OrderedDropoutBatchNorm2d(planes)

        # Downsample path (conv 1×1 + BN) for dimension matching
        self.downsample = downsample
        self.stride = stride
        self.in_planes = in_planes
        self.planes = planes

    def forward(
        self,
        x: torch.Tensor,
        width_ratio: float = 1.0,
        in_width_ratio: float | None = None,
    ) -> torch.Tensor:
        iwr = in_width_ratio if in_width_ratio is not None else width_ratio
        identity = x

        out = self.conv1(x, width_ratio=width_ratio, in_width_ratio=iwr)
        out = self.bn1(out, width_ratio=width_ratio)
        out = F.relu(out, inplace=True)

        out = self.conv2(out, width_ratio=width_ratio, in_width_ratio=width_ratio)
        out = self.bn2(out, width_ratio=width_ratio)

        if self.downsample is not None:
            # Downsample consists of (OrderedDropoutConv2d, OrderedDropoutBatchNorm2d)
            ds_conv, ds_bn = self.downsample[0], self.downsample[1]
            identity = ds_conv(x, width_ratio=width_ratio, in_width_ratio=iwr)
            identity = ds_bn(identity, width_ratio=width_ratio)

        out = out + identity
        out = F.relu(out, inplace=True)
        return out


# ═══════════════════════════════════════════════════════════════════════════
#  ResNet-18 with Ordered Dropout
# ═══════════════════════════════════════════════════════════════════════════

class ResNet18OrderedDropout(nn.Module):
    """ResNet-18 adapted for CIFAR-10 with ordered dropout at every layer.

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

        # ── 4 residual stages ──
        self.layer1 = self._make_layer(
            base_channels[0], base_channels[0], blocks=2, stride=1
        )
        self.layer2 = self._make_layer(
            base_channels[0], base_channels[1], blocks=2, stride=2
        )
        self.layer3 = self._make_layer(
            base_channels[1], base_channels[2], blocks=2, stride=2
        )
        self.layer4 = self._make_layer(
            base_channels[2], base_channels[3], blocks=2, stride=2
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
        width_ratio : fraction of channels to activate (∈ WIDTH_RATIOS)
        """
        # Initial conv — input channels are always 3 (RGB), not scaled
        # so we pass in_width_ratio=1.0 for the very first conv
        in_c = _active_channels(self.base_channels[0], 1.0)  # always 3 → full
        out = self.conv1(x, width_ratio=width_ratio, in_width_ratio=1.0)
        out = self.bn1(out, width_ratio=width_ratio)
        out = F.relu(out, inplace=True)

        # Residual stages — each stage's input ratio equals previous output ratio
        ch = self.base_channels
        out = self._forward_stage(self.layer1, out, width_ratio, width_ratio)
        out = self._forward_stage(self.layer2, out, width_ratio, width_ratio)
        out = self._forward_stage(self.layer3, out, width_ratio, width_ratio)
        out = self._forward_stage(self.layer4, out, width_ratio, width_ratio)

        out = self.avgpool(out)
        out = torch.flatten(out, 1)

        # FC head — output is always num_classes (not scaled)
        out = self.fc(out, width_ratio=width_ratio, out_is_classes=True)
        return out


def resnet18_cifar10(num_classes: int = 10) -> ResNet18OrderedDropout:
    """Convenience constructor."""
    return ResNet18OrderedDropout(num_classes=num_classes)
