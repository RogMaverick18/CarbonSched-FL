"""
Client Selection Strategies for Federated Learning.

Encapsulates the different client selection mechanisms used by each
experimental configuration:
    - RandomSelector: CAMA (configs b, c) — uniform random
    - EnergyGateSelector: FedZero (config a) — binary energy threshold
    - UtilitySelector: CarbonSched-FL (config d) — multi-signal utility
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger


class ClientSelector(ABC):
    """Abstract base class for client selection strategies."""

    @abstractmethod
    def select(
        self,
        round_num: int,
        num_clients: int,
        k: int,
        rng: random.Random,
        **kwargs,
    ) -> Tuple[List[int], str]:
        """Select k clients for a given round.

        Returns
        -------
        selected : list[int]
            Client IDs selected for training.
        action : str
            Scheduling action taken ("SCHEDULED", "DEFERRED", "SKIPPED").
        """
        ...


class RandomSelector(ClientSelector):
    """Uniform random selection (used by CAMA, FedAvg)."""

    def select(
        self,
        round_num: int,
        num_clients: int,
        k: int,
        rng: random.Random,
        **kwargs,
    ) -> Tuple[List[int], str]:
        k = min(k, num_clients)
        selected = sorted(rng.sample(range(num_clients), k))
        return selected, "SCHEDULED"


class EnergyGateSelector(ClientSelector):
    """Binary energy-gated selection with fairness (used by FedZero).

    Parameters
    ----------
    energy_threshold : float
        Minimum renewable energy to participate.
    """

    def __init__(self, energy_threshold: float = 0.3):
        self.energy_threshold = energy_threshold
        self.participation_counts: Dict[int, int] = defaultdict(int)

    def select(
        self,
        round_num: int,
        num_clients: int,
        k: int,
        rng: random.Random,
        energy_signals: Optional[Dict[int, float]] = None,
        **kwargs,
    ) -> Tuple[List[int], str]:
        if energy_signals is None:
            energy_signals = {i: rng.random() for i in range(num_clients)}

        # Filter by energy threshold
        eligible = [
            cid for cid, e in energy_signals.items()
            if e >= self.energy_threshold
        ]

        if not eligible:
            return [], "SKIPPED"

        # Fairness: prioritise underrepresented clients
        eligible.sort(key=lambda c: self.participation_counts[c])

        selected = sorted(eligible[:min(k, len(eligible))])
        for cid in selected:
            self.participation_counts[cid] += 1

        return selected, "SCHEDULED"


class UtilitySelector(ClientSelector):
    """Multi-signal utility-based selection (used by CarbonSched-FL).

    Uses the CarbonSched-FL utility function internally.
    This is a thin wrapper — the actual logic is in CarbonSchedFL.select_clients.
    """

    def __init__(
        self,
        w_carbon: float = 0.35,
        w_data: float = 0.25,
        w_staleness: float = 0.40,
        high_threshold: float = 0.8,
    ):
        self.w_carbon = w_carbon
        self.w_data = w_data
        self.w_staleness = w_staleness
        self.high_threshold = high_threshold
        self.last_participated: Dict[int, int] = {}
        self.client_label_dists: Dict[int, np.ndarray] = {}
        self.global_label_dist: Optional[np.ndarray] = None

    def set_distributions(
        self,
        client_dists: Dict[int, np.ndarray],
        global_dist: np.ndarray,
    ) -> None:
        self.client_label_dists = client_dists
        self.global_label_dist = global_dist

    def select(
        self,
        round_num: int,
        num_clients: int,
        k: int,
        rng: random.Random,
        carbon_intensities: Optional[Dict[int, float]] = None,
        **kwargs,
    ) -> Tuple[List[int], str]:
        if carbon_intensities is None:
            carbon_intensities = {i: rng.random() for i in range(num_clients)}

        # Check deferral
        if all(ci > self.high_threshold for ci in carbon_intensities.values()):
            return [], "DEFERRED"

        # Compute utilities
        from fl_core.algorithms.carbonsched import _js_divergence

        utilities: Dict[int, float] = {}
        for cid in range(num_clients):
            ci = carbon_intensities.get(cid, 0.5)
            C = 1.0 - ci

            D = 0.5
            if self.global_label_dist is not None and cid in self.client_label_dists:
                D = min(1.0, _js_divergence(
                    self.client_label_dists[cid], self.global_label_dist
                ))

            last = self.last_participated.get(cid, -1)
            S = 1.0 if last < 0 else min(1.0, (round_num - last) / float(num_clients))

            utilities[cid] = self.w_carbon * C + self.w_data * D + self.w_staleness * S

        ranked = sorted(utilities.keys(), key=lambda c: utilities[c], reverse=True)
        selected = sorted(ranked[:min(k, len(ranked))])

        for cid in selected:
            self.last_participated[cid] = round_num

        return selected, "SCHEDULED"
