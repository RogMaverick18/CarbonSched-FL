"""
Ordered Weighted Aggregation for Federated Learning with Ordered Dropout.

In standard FedAvg, all clients train the same model and parameters are
simply averaged.  With ordered dropout, each client may train a *submodel*
at a different width ratio.  During aggregation, parameter position ``j``
is averaged only across clients whose width ratio included position ``j``.

Reference:
    CAMA — ordered aggregation strategy
    HeteroFL — weighted aggregation across heterogeneous sub-models
"""

from __future__ import annotations

import copy
from collections import OrderedDict
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from loguru import logger

from fl_core.models.ordered_dropout import (
    _active_channels,
    get_subnet_state_dict,
    set_subnet_state_dict,
    WIDTH_RATIOS,
)


def ordered_weighted_aggregate(
    global_model: nn.Module,
    client_updates: List[Tuple[OrderedDict, float, int]],
) -> nn.Module:
    """Aggregate client updates using ordered weighted averaging.

    Parameters
    ----------
    global_model : nn.Module
        The current global model (full width).
    client_updates : list of (state_dict, width_ratio, num_samples)
        Each entry contains:
        - state_dict: the client's trained sub-model parameters
        - width_ratio: the width ratio used by this client
        - num_samples: size of the client's local dataset

    Returns
    -------
    global_model : nn.Module
        Updated global model after aggregation.
    """
    if not client_updates:
        logger.warning("No client updates to aggregate")
        return global_model

    global_sd = global_model.state_dict()
    aggregated = OrderedDict()

    # For each parameter in the global model
    for name, global_param in global_sd.items():
        # Accumulator: weighted sum of contributions at each position
        weighted_sum = torch.zeros_like(global_param, dtype=torch.float64)
        # Weight accumulator: total sample weight at each position
        weight_sum = torch.zeros_like(global_param, dtype=torch.float64)

        for client_sd, width_ratio, n_samples in client_updates:
            if name not in client_sd:
                continue

            client_param = client_sd[name].to(dtype=torch.float64)
            w = float(n_samples)

            # Add client's contribution at the positions it trained
            if "num_batches_tracked" in name:
                # Just take the max
                weighted_sum = torch.maximum(
                    weighted_sum, client_param.to(weighted_sum.dtype)
                )
                weight_sum = torch.ones_like(weight_sum)
            elif ".bns." in name:
                # Switchable BatchNorm parameter (full tensor for the active width)
                weighted_sum += w * client_param
                weight_sum += w
            elif client_param.dim() >= 2 and global_param.dim() >= 2:
                # Conv/Linear weight
                out_c = client_param.shape[0]
                in_c = client_param.shape[1]
                if global_param.dim() == 4:
                    weighted_sum[:out_c, :in_c, :, :] += w * client_param
                    weight_sum[:out_c, :in_c, :, :] += w
                elif global_param.dim() == 2:
                    weighted_sum[:out_c, :in_c] += w * client_param
                    weight_sum[:out_c, :in_c] += w
            elif client_param.dim() == 1 and global_param.dim() == 1:
                # Bias, BN weight/bias, running stats
                c = client_param.shape[0]
                weighted_sum[:c] += w * client_param
                weight_sum[:c] += w
            else:
                weighted_sum += w * client_param
                weight_sum += w

        # Compute weighted average where we have contributions
        mask = weight_sum > 0
        result = global_param.to(dtype=torch.float64).clone()
        result[mask] = weighted_sum[mask] / weight_sum[mask]

        aggregated[name] = result.to(global_param.dtype)

    global_model.load_state_dict(aggregated)
    return global_model


def fedavg_aggregate(
    global_model: nn.Module,
    client_updates: List[Tuple[OrderedDict, int]],
) -> nn.Module:
    """Standard FedAvg aggregation (all clients train full model).

    Parameters
    ----------
    global_model : nn.Module
        The current global model.
    client_updates : list of (state_dict, num_samples)
        Each entry contains the client's full state dict and dataset size.

    Returns
    -------
    global_model : nn.Module
        Updated global model.
    """
    if not client_updates:
        logger.warning("No client updates to aggregate")
        return global_model

    total_samples = sum(n for _, n in client_updates)
    if total_samples == 0:
        return global_model

    global_sd = global_model.state_dict()
    aggregated = OrderedDict()

    for name, param in global_sd.items():
        weighted_sum = torch.zeros_like(param, dtype=torch.float64)

        for client_sd, n_samples in client_updates:
            if name in client_sd:
                w = float(n_samples) / float(total_samples)
                weighted_sum += w * client_sd[name].to(dtype=torch.float64)

        aggregated[name] = weighted_sum.to(param.dtype)

    global_model.load_state_dict(aggregated)
    return global_model
