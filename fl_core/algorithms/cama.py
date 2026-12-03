"""
CAMA — Carbon-Aware Model Adaptation for Federated Learning.

Core algorithm: adaptive model-size selection based on simulated renewable
energy availability signals, with ordered dropout for variable-width
sub-model training and ordered weighted aggregation.

Algorithm per round:
    1. Server broadcasts full global model
    2. Randomly select K clients (K=1–2 of 10, i.e. 10–20% participation)
    3. Each selected client receives a renewable energy signal ∈ [0, 1]
    4. Energy signal maps to width ratio:  0.25 / 0.50 / 0.75 / 1.00
    5. Client trains only the first (ratio × C) channels (ordered dropout)
    6. Server aggregates using ordered weighted averaging

Reference:
    CAMA — "Energy-efficient Federated Learning with Dynamic Model Size
    Allocation" (arXiv 2024, denoslab/CAMA)
"""

from __future__ import annotations

import copy
import random
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from loguru import logger

from fl_core.aggregation import ordered_weighted_aggregate
from fl_core.models.ordered_dropout import (
    get_subnet_state_dict,
    quantize_to_width_ratio,
    WIDTH_RATIOS,
)


class CAMAAlgorithm:
    """CAMA: Carbon-Aware Model Adaptation.

    Parameters
    ----------
    num_clients : int
        Total number of FL clients.
    clients_per_round : int
        Number of clients selected each round (10–20% of total).
    local_epochs : int
        Number of local training epochs per round.
    lr : float
        Client learning rate.
    num_rounds : int
        Total number of FL rounds (for cosine annealing).
    momentum : float
        SGD momentum.
    weight_decay : float
        L2 regularisation.
    device : str
        "cuda" or "cpu".
    """

    def __init__(
        self,
        num_clients: int = 10,
        clients_per_round: int = 1,
        local_epochs: int = 5,
        lr: float = 0.01,
        num_rounds: int = 100,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        device: str = "cpu",
    ):
        self.num_clients = num_clients
        self.clients_per_round = clients_per_round
        self.local_epochs = local_epochs
        self.lr = lr
        self.num_rounds = num_rounds
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.device = device

    def select_clients(
        self,
        round_num: int,
        rng: random.Random,
    ) -> List[int]:
        """Random client selection — select K of N (10–20% participation)."""
        k = min(self.clients_per_round, self.num_clients)
        return sorted(rng.sample(range(self.num_clients), k))

    def get_width_ratio(self, energy_signal: float) -> float:
        """Map continuous renewable energy signal to discrete width ratio.

        Parameters
        ----------
        energy_signal : float ∈ [0, 1]
            Renewable energy availability (0 = no renewable, 1 = fully green).

        Returns
        -------
        width_ratio : float
            One of [0.25, 0.50, 0.75, 1.00].
        """
        return quantize_to_width_ratio(energy_signal)

    def _get_cosine_lr(self, round_num: int) -> float:
        """Cosine annealing learning rate schedule."""
        import math
        return self.lr * 0.5 * (1 + math.cos(math.pi * round_num / self.num_rounds))

    def train_client(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        width_ratio: float,
        round_num: int,
    ) -> Tuple[OrderedDict, float, int]:
        """Train a sub-model on one client's local data.

        The client trains only the first (width_ratio × channels) at each
        layer, using ordered dropout.

        Returns
        -------
        subnet_sd : OrderedDict
            Trained sub-model state dict (only the active parameters).
        width_ratio : float
            The width ratio used for training.
        num_samples : int
            Number of unique training samples.
        """
        model = copy.deepcopy(model).to(self.device)
        model.train()

        current_lr = self._get_cosine_lr(round_num)
        optimizer = optim.SGD(
            model.parameters(),
            lr=current_lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )
        criterion = nn.CrossEntropyLoss()
        num_samples = 0

        for epoch in range(self.local_epochs):
            for batch_x, batch_y in dataloader:
                batch_x = batch_x.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)

                optimizer.zero_grad()
                # Forward with ordered dropout at the assigned width ratio
                logits = model(batch_x, width_ratio=width_ratio)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                num_samples += batch_x.size(0)

        num_samples = num_samples // self.local_epochs

        # Extract only the trained sub-model parameters
        subnet_sd = get_subnet_state_dict(model, width_ratio)

        return subnet_sd, width_ratio, num_samples

    def run_round(
        self,
        round_num: int,
        global_model: nn.Module,
        client_loaders: Dict[int, DataLoader],
        rng: random.Random,
        energy_signals: Optional[Dict[int, float]] = None,
        **kwargs,
    ) -> Tuple[nn.Module, Dict[str, Any]]:
        """Execute one CAMA FL round.

        Parameters
        ----------
        round_num : int
            Current round number.
        global_model : nn.Module
            Current global model (full width).
        client_loaders : dict
            Per-client DataLoaders.
        rng : random.Random
            Seeded RNG for reproducibility.
        energy_signals : dict, optional
            Mapping client_id → renewable energy signal ∈ [0, 1].
            If None, random signals are generated.

        Returns
        -------
        global_model : nn.Module
            Updated global model.
        round_info : dict
            Metadata: selected clients, width ratios, action.
        """
        # Select clients
        selected = self.select_clients(round_num, rng)

        # Determine energy signals
        if energy_signals is None:
            energy_signals = {
                cid: rng.random() for cid in range(self.num_clients)
            }

        # Train each selected client at its energy-determined width
        updates: List[Tuple[OrderedDict, float, int]] = []
        width_ratios_used: List[float] = []

        for client_id in selected:
            energy = energy_signals.get(client_id, rng.random())
            width_ratio = self.get_width_ratio(energy)
            width_ratios_used.append(width_ratio)

            logger.debug(
                f"Round {round_num} | Client {client_id}: "
                f"energy={energy:.3f} → width={width_ratio}"
            )

            subnet_sd, wr, n_samples = self.train_client(
                global_model, client_loaders[client_id],
                width_ratio, round_num,
            )
            updates.append((subnet_sd, wr, n_samples))

        # Ordered weighted aggregation
        global_model = ordered_weighted_aggregate(global_model, updates)

        return global_model, {
            "selected_clients": selected,
            "num_updates": len(updates),
            "width_ratios": width_ratios_used,
            "energy_signals": {cid: energy_signals.get(cid, 0) for cid in selected},
            "action": "SCHEDULED",
        }
