"""
Simple CNN with Ordered Dropout for MNIST.

Architecture (matching CAMA's MNIST setup):
    Conv1: 1→32, 5×5  → BN → ReLU → MaxPool(2)
    Conv2: 32→64, 5×5 → BN → ReLU → MaxPool(2)
    FC1:   1024→512 → BN1d → ReLU
    FC2:   512→10

All layers use ordered-dropout variants so the network width can be
dynamically adjusted via a runtime ``width_ratio``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fl_core.models.ordered_dropout import (
    OrderedDropoutConv2d,
    OrderedDropoutBatchNorm2d,
    OrderedDropoutBatchNorm1d,
    OrderedDropoutLinear,
    _active_channels,
)


class CNNOrderedDropout(nn.Module):
    """2-Conv + 2-FC CNN for MNIST with ordered dropout."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.num_classes = num_classes

        # ── Conv layers ──
        self.conv1 = OrderedDropoutConv2d(1, 32, kernel_size=5, padding=2, bias=False)
        self.bn1 = OrderedDropoutBatchNorm2d(32)

        self.conv2 = OrderedDropoutConv2d(32, 64, kernel_size=5, padding=2, bias=False)
        self.bn2 = OrderedDropoutBatchNorm2d(64)

        # ── FC layers ──
        # After two 2×2 maxpools on 28×28 input: 28/2/2 = 7 → 7×7×64 = 3136
        self.fc1 = OrderedDropoutLinear(64 * 7 * 7, 512)
        self.bn_fc1 = OrderedDropoutBatchNorm1d(512)

        self.fc2 = OrderedDropoutLinear(512, num_classes)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, OrderedDropoutConv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (OrderedDropoutBatchNorm2d, OrderedDropoutBatchNorm1d)):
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

    def forward(self, x: torch.Tensor, width_ratio: float = 1.0) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, 1, 28, 28) — MNIST images
        width_ratio : fraction of channels/neurons to activate
        """
        # Conv1: input channels=1 (grayscale, not scaled)
        out = self.conv1(x, width_ratio=width_ratio, in_width_ratio=1.0)
        out = self.bn1(out, width_ratio=width_ratio)
        out = F.relu(out, inplace=True)
        out = F.max_pool2d(out, 2)

        # Conv2
        out = self.conv2(out, width_ratio=width_ratio, in_width_ratio=width_ratio)
        out = self.bn2(out, width_ratio=width_ratio)
        out = F.relu(out, inplace=True)
        out = F.max_pool2d(out, 2)

        # Flatten — number of features depends on active channels
        active_conv2_out = _active_channels(64, width_ratio)
        out = out.view(out.size(0), -1)

        # FC1: in_features = active_conv2_out × 7 × 7
        # We need to handle the input width ratio for FC1 specially because
        # the flattened dimension is (active_channels × 7 × 7), not a simple
        # channel-sliced dimension.  Use the raw flattened features.
        fc1_in = _active_channels(64 * 7 * 7, width_ratio)
        fc1_out = _active_channels(512, width_ratio)
        w = self.fc1.weight[:fc1_out, :fc1_in]
        b = self.fc1.bias[:fc1_out] if self.fc1.bias is not None else None
        out = F.linear(out[:, :fc1_in], w, b)

        out = self.bn_fc1(out, width_ratio=width_ratio)
        out = F.relu(out, inplace=True)

        # FC2: output is always num_classes
        out = self.fc2(out, width_ratio=width_ratio, out_is_classes=True)
        return out


def cnn_mnist(num_classes: int = 10) -> CNNOrderedDropout:
    """Convenience constructor."""
    return CNNOrderedDropout(num_classes=num_classes)
