"""
Ordered Dropout — Core building block for CAMA's adaptive model-sizing.

Channels/neurons are importance-ordered so that the first k positions are
always retained when operating at a reduced width ratio.  During aggregation
the server only averages parameter positions that were active on each client.

Reference:
    CAMA — "Energy-efficient Federated Learning with Dynamic Model Size
    Allocation" (arXiv 2024, denoslab/CAMA)

Width ratios supported:  [0.25, 0.5, 0.75, 1.0]
"""

from __future__ import annotations

import copy
import math
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Canonical width ratios (4 model-size levels, matching CAMA) ──────────
WIDTH_RATIOS: List[float] = [0.25, 0.50, 0.75, 1.0]


def _active_channels(total: int, width_ratio: float) -> int:
    """Number of channels/neurons retained at a given width ratio."""
    active = max(1, int(math.ceil(total * width_ratio)))
    return min(active, total)


# ═══════════════════════════════════════════════════════════════════════════
#  Ordered-Dropout Conv2d
# ═══════════════════════════════════════════════════════════════════════════

class OrderedDropoutConv2d(nn.Module):
    """Conv2d whose output (and optionally input) channels are sliced
    according to a runtime ``width_ratio``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = False,
        groups: int = 1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.groups = groups

        # Full-size weight tensor — sliced at forward time
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, kernel_size, kernel_size)
        )
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(
        self,
        x: torch.Tensor,
        width_ratio: float = 1.0,
        in_width_ratio: float | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, C_in_active, H, W)
        width_ratio : controls how many *output* channels are kept
        in_width_ratio : controls how many *input* channels are used
                         (defaults to ``width_ratio`` if not given)
        """
        out_c = _active_channels(self.out_channels, width_ratio)
        in_wr = in_width_ratio if in_width_ratio is not None else width_ratio
        in_c = _active_channels(self.in_channels // self.groups, in_wr)

        w = self.weight[:out_c, :in_c, :, :]
        b = self.bias[:out_c] if self.bias is not None else None
        return F.conv2d(x, w, b, self.stride, self.padding, groups=self.groups)

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding}, bias={self.bias is not None}"
        )


# ═══════════════════════════════════════════════════════════════════════════
#  Ordered-Dropout Linear
# ═══════════════════════════════════════════════════════════════════════════

class OrderedDropoutLinear(nn.Module):
    """Fully-connected layer whose input and output features are sliced
    according to a runtime ``width_ratio``."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(
        self,
        x: torch.Tensor,
        width_ratio: float = 1.0,
        in_width_ratio: float | None = None,
        out_is_classes: bool = False,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        out_is_classes : if True, *all* output neurons are kept regardless
                         of ``width_ratio`` (e.g. the final classification head).
        """
        if out_is_classes:
            out_f = self.out_features
        else:
            out_f = _active_channels(self.out_features, width_ratio)
        in_wr = in_width_ratio if in_width_ratio is not None else width_ratio
        in_f = _active_channels(self.in_features, in_wr)

        w = self.weight[:out_f, :in_f]
        b = self.bias[:out_f] if self.bias is not None else None
        return F.linear(x, w, b)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


# ═══════════════════════════════════════════════════════════════════════════
#  Switchable BatchNorm2d and BatchNorm1d for Ordered Dropout
# ═══════════════════════════════════════════════════════════════════════════

class SwitchableBatchNorm2d(nn.Module):
    """Switchable BatchNorm for adaptive-width 2D convolutional layers.

    Maintains independent BatchNorm2d layers for each canonical width ratio
    in [0.25, 0.50, 0.75, 1.0]. This eliminates cross-width internal covariate
    shift: narrow sub-models update and normalize against their own statistics,
    preventing non-IID client updates from destabilizing the full model.
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        width_ratios: Tuple[float, ...] = (0.25, 0.50, 0.75, 1.0),
    ):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.width_ratios = width_ratios

        self.bns = nn.ModuleDict()
        for w in width_ratios:
            c = _active_channels(num_features, w)
            key = f"bn_{int(round(w * 100))}"
            self.bns[key] = nn.BatchNorm2d(c, eps=eps, momentum=momentum)

    @staticmethod
    def get_bn_key(width_ratio: float) -> str:
        closest = min(WIDTH_RATIOS, key=lambda w: abs(w - width_ratio))
        return f"bn_{int(round(closest * 100))}"

    def forward(self, x: torch.Tensor, width_ratio: float = 1.0) -> torch.Tensor:
        key = self.get_bn_key(width_ratio)
        return self.bns[key](x)

    def extra_repr(self) -> str:
        return f"num_features={self.num_features}, eps={self.eps}, momentum={self.momentum}"


# Backwards compatibility alias
OrderedDropoutBatchNorm2d = SwitchableBatchNorm2d


class SwitchableBatchNorm1d(nn.Module):
    """Switchable BatchNorm for adaptive-width 1D fully connected layers."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        width_ratios: Tuple[float, ...] = (0.25, 0.50, 0.75, 1.0),
    ):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.width_ratios = width_ratios

        self.bns = nn.ModuleDict()
        for w in width_ratios:
            c = _active_channels(num_features, w)
            key = f"bn_{int(round(w * 100))}"
            self.bns[key] = nn.BatchNorm1d(c, eps=eps, momentum=momentum)

    @staticmethod
    def get_bn_key(width_ratio: float) -> str:
        closest = min(WIDTH_RATIOS, key=lambda w: abs(w - width_ratio))
        return f"bn_{int(round(closest * 100))}"

    def forward(self, x: torch.Tensor, width_ratio: float = 1.0) -> torch.Tensor:
        key = self.get_bn_key(width_ratio)
        return self.bns[key](x)

    def extra_repr(self) -> str:
        return f"num_features={self.num_features}, eps={self.eps}, momentum={self.momentum}"


# Backwards compatibility alias
OrderedDropoutBatchNorm1d = SwitchableBatchNorm1d


# ═══════════════════════════════════════════════════════════════════════════
#  Subnet extraction / injection helpers
# ═══════════════════════════════════════════════════════════════════════════

def get_subnet_state_dict(
    model: nn.Module,
    width_ratio: float,
) -> OrderedDict:
    """Extract the ordered sub-model state dict at ``width_ratio``.

    For conv/linear weights, slices the active channel dimensions.
    For Switchable BatchNorm, extracts only the BN layer corresponding
    to the active ``width_ratio``.
    """
    subnet = OrderedDict()
    full_sd = model.state_dict()
    active_bn_key = SwitchableBatchNorm2d.get_bn_key(width_ratio)

    for name, param in full_sd.items():
        # Handle Switchable BatchNorm parameters
        if ".bns." in name:
            if f".bns.{active_bn_key}." in name:
                subnet[name] = param.clone()
            # Non-active BN parameters are omitted so they do not contaminate aggregation
            continue

        # Conv2d / Linear weights
        if "weight" in name and param.dim() >= 2:
            out_c = _active_channels(param.shape[0], width_ratio)
            in_c = _active_channels(param.shape[1], width_ratio)
            if param.dim() == 4:
                subnet[name] = param[:out_c, :in_c, :, :].clone()
            elif param.dim() == 2:
                subnet[name] = param[:out_c, :in_c].clone()
            else:
                subnet[name] = param[:out_c].clone()
        elif "bias" in name and param.dim() == 1:
            out_c = _active_channels(param.shape[0], width_ratio)
            subnet[name] = param[:out_c].clone()
        elif "num_batches_tracked" in name:
            subnet[name] = param.clone()
        else:
            subnet[name] = param.clone()

    return subnet


def set_subnet_state_dict(
    model: nn.Module,
    subnet_sd: OrderedDict,
    width_ratio: float,
) -> None:
    """Load a subnet state dict back into the full model at the
    corresponding ordered positions."""
    full_sd = model.state_dict()

    for name, sub_param in subnet_sd.items():
        if name not in full_sd:
            continue
        full_param = full_sd[name]

        if ".bns." in name:
            full_param.copy_(sub_param)
        elif "weight" in name and sub_param.dim() >= 2 and full_param.dim() >= 2:
            out_c = sub_param.shape[0]
            in_c = sub_param.shape[1]
            if full_param.dim() == 4:
                full_param[:out_c, :in_c, :, :] = sub_param
            elif full_param.dim() == 2:
                full_param[:out_c, :in_c] = sub_param
        elif sub_param.dim() <= 1 and full_param.dim() <= 1:
            c = sub_param.shape[0]
            full_param[:c] = sub_param
        else:
            full_param.copy_(sub_param)

        full_sd[name] = full_param

    model.load_state_dict(full_sd)


def quantize_to_width_ratio(energy_signal: float) -> float:
    """Map a continuous energy signal ∈ [0, 1] to one of the four
    discrete width ratios used by CAMA and CarbonSched-FL.

    Mapping:
        energy < 0.25  →  0.25  (severe carbon constraint: 25% width)
        energy < 0.45  →  0.50  (moderate carbon constraint: 50% width)
        energy < 0.65  →  0.75  (light carbon constraint: 75% width)
        energy ≥ 0.65  →  1.00  (clean grid: scale up to 100% full capacity)
    """
    for i, threshold in enumerate([0.25, 0.45, 0.65]):
        if energy_signal < threshold:
            return WIDTH_RATIOS[i]
    return WIDTH_RATIOS[-1]


@torch.no_grad()
def calibrate_bn(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device | str = "cpu",
    width_ratio: float = 1.0,
    num_batches: int = 10,
) -> None:
    """Calibrate the BatchNorm running statistics for a specific width ratio.

    Passes minibatches through the model in training mode (without calculating
    gradients) to compute empirical running mean and running variance before evaluation.
    This completely eliminates evaluation-time scale mismatch.
    """
    model.train()
    batch_count = 0
    for batch in dataloader:
        if batch_count >= num_batches:
            break
        if isinstance(batch, (list, tuple)):
            batch_x = batch[0]
        else:
            batch_x = batch
        batch_x = batch_x.to(device, non_blocking=True)
        _ = model(batch_x, width_ratio=width_ratio)
        batch_count += 1
    model.eval()

