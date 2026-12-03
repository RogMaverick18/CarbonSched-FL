"""
FL Client — Local training worker for CarbonSched-FL experiments.

In standalone mode, this module is not used directly — the server
calls the algorithm's ``train_client()`` method inline.

In K8s mode, each client runs as a separate pod that:
    1. Connects to the FL server via gRPC
    2. Receives the global model and assigned width ratio
    3. Trains on its local data partition
    4. Sends updated parameters back to the server

This file provides the client-side training logic and the K8s
pod entrypoint.
"""

from __future__ import annotations

import copy
import os
import pickle
import time
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from loguru import logger

from fl_core.models.ordered_dropout import get_subnet_state_dict


class FLClient:
    """Federated Learning Client.

    Parameters
    ----------
    client_id : int
        Unique client identifier.
    dataloader : DataLoader
        Client's local data partition.
    device : str
        Training device ("cuda" or "cpu").
    local_epochs : int
        Number of local training epochs.
    lr : float
        Learning rate.
    momentum : float
        SGD momentum.
    weight_decay : float
        L2 regularisation.
    """

    def __init__(
        self,
        client_id: int,
        dataloader: DataLoader,
        device: str = "cpu",
        local_epochs: int = 5,
        lr: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
    ):
        self.client_id = client_id
        self.dataloader = dataloader
        self.device = device
        self.local_epochs = local_epochs
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay

    @property
    def num_samples(self) -> int:
        """Total number of samples in this client's dataset."""
        if hasattr(self.dataloader.dataset, '__len__'):
            return len(self.dataloader.dataset)
        return 0

    def train(
        self,
        global_model: nn.Module,
        width_ratio: float = 1.0,
        current_lr: Optional[float] = None,
    ) -> Tuple[OrderedDict, float, int, Dict[str, Any]]:
        """Train the model on local data.

        Parameters
        ----------
        global_model : nn.Module
            Current global model to fine-tune.
        width_ratio : float
            Width ratio for ordered dropout (1.0 = full model).
        current_lr : float, optional
            Override learning rate (e.g., from cosine annealing).

        Returns
        -------
        state_dict : OrderedDict
            Trained (sub-)model parameters.
        width_ratio : float
            The width ratio used.
        num_samples : int
            Number of unique training samples.
        metadata : dict
            Training metadata (loss, duration, etc.).
        """
        model = copy.deepcopy(global_model).to(self.device)
        model.train()

        lr = current_lr if current_lr is not None else self.lr
        optimizer = optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )
        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        start_time = time.time()

        for epoch in range(self.local_epochs):
            epoch_loss = 0.0
            for batch_x, batch_y in self.dataloader:
                batch_x = batch_x.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)

                optimizer.zero_grad()
                logits = model(batch_x, width_ratio=width_ratio)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * batch_x.size(0)
                _, predicted = logits.max(1)
                total_correct += predicted.eq(batch_y).sum().item()
                total_samples += batch_x.size(0)

            total_loss += epoch_loss

        duration = time.time() - start_time
        unique_samples = total_samples // self.local_epochs
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        train_acc = total_correct / total_samples if total_samples > 0 else 0.0

        # Extract subnet if using ordered dropout
        if width_ratio < 1.0:
            state_dict = get_subnet_state_dict(model, width_ratio)
        else:
            state_dict = model.state_dict()

        metadata = {
            "client_id": self.client_id,
            "width_ratio": width_ratio,
            "avg_loss": avg_loss,
            "train_accuracy": train_acc,
            "duration_s": duration,
            "num_samples": unique_samples,
        }

        logger.debug(
            f"Client {self.client_id}: width={width_ratio:.2f}, "
            f"loss={avg_loss:.4f}, acc={train_acc:.3f}, "
            f"time={duration:.1f}s"
        )

        return state_dict, width_ratio, unique_samples, metadata


if __name__ == "__main__":
    """K8s pod entrypoint for FL client."""
    import argparse

    # Read configuration from environment variables (set by K8s pod spec)
    client_id = int(os.environ.get("CLIENT_ID", "0"))
    server_address = os.environ.get("SERVER_ADDRESS", "fl-server:50051")
    width_ratio = float(os.environ.get("WIDTH_RATIO", "1.0"))
    dataset = os.environ.get("DATASET", "cifar10")
    round_num = int(os.environ.get("ROUND_NUM", "0"))

    logger.info(
        f"FL Client {client_id} starting: "
        f"server={server_address}, width={width_ratio}, "
        f"dataset={dataset}, round={round_num}"
    )

    # In K8s mode, the client would connect to the server via gRPC,
    # receive the model, train, and send back updates.
    # For now, this serves as the pod entrypoint skeleton.
    logger.info(f"FL Client {client_id} completed round {round_num}")
