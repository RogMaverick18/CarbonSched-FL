"""
FedZero — Renewable-Energy-Aware Federated Learning Baseline.

FedZero only trains clients that have available renewable energy.
Unlike CAMA's continuous model-size adaptation, FedZero uses a binary
energy gate: a client either participates (full model) or does not.

Key features:
    - Binary energy gate: participate only if renewable_energy > threshold
    - Full model trained (width_ratio always 1.0, no ordered dropout)
    - Standard FedAvg aggregation
    - Fairness: underrepresented clients get priority when multiple
      clients have energy available
    - When no clients have energy: round is skipped

Reference:
    FedZero — "Towards Zero-Carbon Federated Learning via Renewable
    Excess Energy" (d-nb.info / BIFOLD, 2024)
"""

from __future__ import annotations

import copy
import random
from collections import OrderedDict, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from loguru import logger

from fl_core.aggregation import fedavg_aggregate


class FedZeroAlgorithm:
    """FedZero: renewable-aware FL baseline.

    Parameters
    ----------
    num_clients : int
        Total number of FL clients.
    clients_per_round : int
        Max clients to select per round (actual number may be lower
        if fewer clients have energy).
    energy_threshold : float
        Minimum renewable energy signal to participate (binary gate).
    local_epochs : int
        Number of local training epochs.
    lr : float
        Client learning rate.
    num_rounds : int
        Total FL rounds (for LR scheduling).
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
        energy_threshold: float = 0.3,
        local_epochs: int = 5,
        lr: float = 0.01,
        num_rounds: int = 100,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        device: str = "cpu",
    ):
        self.num_clients = num_clients
        self.clients_per_round = clients_per_round
        self.energy_threshold = energy_threshold
        self.local_epochs = local_epochs
        self.lr = lr
        self.num_rounds = num_rounds
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.device = device

        # Fairness: track cumulative participation count per client
        self.participation_counts: Dict[int, int] = defaultdict(int)

    def select_clients(
        self,
        round_num: int,
        rng: random.Random,
        energy_signals: Dict[int, float],
    ) -> List[int]:
        """Select clients with available energy, prioritising underrepresented.

        Parameters
        ----------
        energy_signals : dict
            Mapping client_id → renewable energy ∈ [0, 1].

        Returns
        -------
        selected : list[int]
            Client IDs that will train this round (may be empty).
        """
        # Filter: only clients above the energy threshold
        eligible = [
            cid for cid, energy in energy_signals.items()
            if energy >= self.energy_threshold
        ]

        if not eligible:
            logger.info(f"Round {round_num}: No clients have sufficient energy — skipping")
            return []

        # Fairness: sort eligible clients by participation count (ascending)
        # so underrepresented clients are selected first
        eligible.sort(key=lambda cid: self.participation_counts[cid])

        k = min(self.clients_per_round, len(eligible))
        selected = eligible[:k]

        # Update participation counts
        for cid in selected:
            self.participation_counts[cid] += 1

        return sorted(selected)

    def _get_cosine_lr(self, round_num: int) -> float:
        """Cosine annealing learning rate schedule."""
        import math
        return self.lr * 0.5 * (1 + math.cos(math.pi * round_num / self.num_rounds))

    def train_client(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        round_num: int,
    ) -> Tuple[OrderedDict, int]:
        """Train the full model on one client's data (width_ratio = 1.0).

        Returns
        -------
        state_dict : OrderedDict
            Trained model parameters.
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
                # FedZero: always full model (width_ratio=1.0)
                logits = model(batch_x, width_ratio=1.0)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                num_samples += batch_x.size(0)

        num_samples = num_samples // self.local_epochs
        return model.state_dict(), num_samples

    def run_round(
        self,
        round_num: int,
        global_model: nn.Module,
        client_loaders: Dict[int, DataLoader],
        rng: random.Random,
        energy_signals: Optional[Dict[int, float]] = None,
        **kwargs,
    ) -> Tuple[nn.Module, Dict[str, Any]]:
        """Execute one FedZero FL round.

        Returns
        -------
        global_model : nn.Module
            Updated global model (unchanged if round skipped).
        round_info : dict
            Metadata: selected clients, action (SCHEDULED/SKIPPED).
        """
        # Generate energy signals if not provided
        if energy_signals is None:
            energy_signals = {
                cid: rng.random() for cid in range(self.num_clients)
            }

        # Select clients (energy-gated + fairness)
        selected = self.select_clients(round_num, rng, energy_signals)

        if not selected:
            return global_model, {
                "selected_clients": [],
                "num_updates": 0,
                "width_ratios": [],
                "energy_signals": energy_signals,
                "action": "SKIPPED",
            }

        # Train each selected client (full model)
        updates: List[Tuple[OrderedDict, int]] = []
        for client_id in selected:
            logger.debug(
                f"Round {round_num} | FedZero Client {client_id}: "
                f"energy={energy_signals.get(client_id, 0):.3f} (above threshold)"
            )
            sd, n = self.train_client(
                global_model, client_loaders[client_id], round_num
            )
            updates.append((sd, n))

        # Standard FedAvg aggregation (all full-width models)
        global_model = fedavg_aggregate(global_model, updates)

        return global_model, {
            "selected_clients": selected,
            "num_updates": len(updates),
            "width_ratios": [1.0] * len(selected),
            "energy_signals": {cid: energy_signals.get(cid, 0) for cid in selected},
            "action": "SCHEDULED",
        }
