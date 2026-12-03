"""
Standard FedAvg algorithm — baseline reference implementation.

All clients train the full model (width_ratio=1.0) and parameters are
aggregated via weighted averaging.  This is used internally as a building
block; configs (a-d) use FedZero, CAMA, or CarbonSched-FL instead.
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

from fl_core.aggregation import fedavg_aggregate


class FedAvgAlgorithm:
    """Standard Federated Averaging.

    Parameters
    ----------
    num_clients : int
        Total number of FL clients.
    clients_per_round : int
        Number of clients selected each round.
    local_epochs : int
        Number of local training epochs per round.
    lr : float
        Client learning rate.
    momentum : float
        SGD momentum.
    weight_decay : float
        L2 regularisation weight.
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
        """Random client selection (uniform without replacement)."""
        k = min(self.clients_per_round, self.num_clients)
        return sorted(rng.sample(range(self.num_clients), k))

    def train_client(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        round_num: int,
    ) -> Tuple[OrderedDict, int]:
        """Train the full model on one client's data.

        Returns
        -------
        state_dict : OrderedDict
            Trained model parameters.
        num_samples : int
            Number of training samples.
        """
        model = copy.deepcopy(model).to(self.device)
        model.train()

        optimizer = optim.SGD(
            model.parameters(),
            lr=self.lr,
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
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                num_samples += batch_x.size(0)

        # Divide by epochs to get unique samples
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
        """Execute one FL round.

        Returns
        -------
        global_model : nn.Module
            Updated global model.
        round_info : dict
            Metadata about the round (selected clients, etc.).
        """
        selected = self.select_clients(round_num, rng)
        updates: List[Tuple[OrderedDict, int]] = []

        for client_id in selected:
            sd, n = self.train_client(
                global_model, client_loaders[client_id], round_num
            )
            updates.append((sd, n))

        global_model = fedavg_aggregate(global_model, updates)

        return global_model, {
            "selected_clients": selected,
            "num_updates": len(updates),
            "width_ratios": [1.0] * len(selected),
            "action": "SCHEDULED",
        }
