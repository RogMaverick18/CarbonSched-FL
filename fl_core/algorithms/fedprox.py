"""
FedProx — Federated Optimization in Heterogeneous Networks (MLSys 2020).

Baseline implementation that adds a proximal regularization term to the local
loss function to mitigate client drift under non-IID data distributions:

    L_prox = L_CE + (mu / 2) * ||w - w_global||^2

Reference:
    Li et al., "Federated Optimization in Heterogeneous Networks", MLSys 2020.
"""

from __future__ import annotations

import copy
import math
import random
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from loguru import logger

from fl_core.aggregation import fedavg_aggregate


class FedProxAlgorithm:
    """FedProx algorithm with proximal term regularization.

    Parameters
    ----------
    num_clients : int
        Total number of FL clients.
    clients_per_round : int
        Number of clients selected each round.
    mu : float
        Proximal term regularizer weight (default: 0.01).
    local_epochs : int
        Number of local training epochs per round.
    lr : float
        Client learning rate.
    num_rounds : int
        Total FL rounds (for cosine annealing).
    momentum : float
        SGD momentum.
    weight_decay : float
        L2 regularization weight.
    device : str
        "cuda" or "cpu".
    """

    def __init__(
        self,
        num_clients: int = 10,
        clients_per_round: int = 1,
        mu: float = 0.01,
        local_epochs: int = 5,
        lr: float = 0.01,
        num_rounds: int = 100,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        device: str = "cpu",
    ):
        self.num_clients = num_clients
        self.clients_per_round = clients_per_round
        self.mu = mu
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
        """Random client selection (uniform without replacement)."""
        k = min(self.clients_per_round, self.num_clients)
        return sorted(rng.sample(range(self.num_clients), k))

    def _get_cosine_lr(self, round_num: int) -> float:
        """Cosine annealing learning rate schedule."""
        return self.lr * 0.5 * (1 + math.cos(math.pi * round_num / self.num_rounds))

    def train_client(
        self,
        global_model: nn.Module,
        dataloader: DataLoader,
        round_num: int,
    ) -> Tuple[OrderedDict, int]:
        """Train full model on one client with proximal regularization.

        L = CrossEntropy + (mu / 2) * sum(||w - w_global||^2)
        """
        model = copy.deepcopy(global_model).to(self.device)
        model.train()

        # Freeze global parameters reference for proximal term
        global_params = [p.detach().clone() for p in global_model.parameters()]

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
                logits = model(batch_x, width_ratio=1.0)
                ce_loss = criterion(logits, batch_y)

                # Proximal regularization term
                prox_term = 0.0
                if self.mu > 0:
                    for p, g_p in zip(model.parameters(), global_params):
                        prox_term += (p - g_p).norm(2) ** 2
                    loss = ce_loss + 0.5 * self.mu * prox_term
                else:
                    loss = ce_loss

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
        **kwargs,
    ) -> Tuple[nn.Module, Dict[str, Any]]:
        """Execute one FedProx round."""
        selected = self.select_clients(round_num, rng)
        updates: List[Tuple[OrderedDict, int]] = []

        for cid in selected:
            state_dict, n_samples = self.train_client(
                global_model, client_loaders[cid], round_num
            )
            updates.append((state_dict, n_samples))

        global_model = fedavg_aggregate(global_model, updates)

        return global_model, {
            "selected_clients": selected,
            "num_updates": len(updates),
            "width_ratios": [1.0] * len(selected),
            "action": "SCHEDULED",
        }
