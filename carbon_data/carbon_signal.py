"""
Unified Carbon Signal Interface.

Provides a single ``CarbonSignal`` class that transparently switches
between the UK Carbon Intensity API (real data) and the synthetic
generator (fallback), offering a consistent interface for the FL
algorithms and the K8s scheduler.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional

from loguru import logger

from carbon_data.carbon_api import UKCarbonIntensityAPI
from carbon_data.synthetic_carbon import SyntheticCarbonGenerator


class CarbonSignal:
    """Unified interface for carbon intensity data.

    Parameters
    ----------
    source : str
        "api" (UK Carbon Intensity) or "synthetic" (generated).
    seed : int
        Random seed for synthetic generator.
    num_regions : int
        Number of FL regions.
    max_intensity : float
        Maximum carbon intensity for normalisation (gCO₂/kWh).
    """

    def __init__(
        self,
        source: str = "api",
        seed: int = 42,
        num_regions: int = 5,
        max_intensity: float = 650.0,
    ):
        self.source = source
        self.num_regions = num_regions
        self.max_intensity = max_intensity

        self._api: Optional[UKCarbonIntensityAPI] = None
        self._synthetic: Optional[SyntheticCarbonGenerator] = None

        if source == "api":
            self._api = UKCarbonIntensityAPI()
            if not self._api.is_available():
                logger.warning(
                    "UK Carbon API not reachable — falling back to synthetic"
                )
                self.source = "synthetic"
                self._synthetic = SyntheticCarbonGenerator(seed=seed, num_regions=num_regions)
        else:
            self._synthetic = SyntheticCarbonGenerator(seed=seed, num_regions=num_regions)

        # Time-series cursor for round-to-timestamp mapping
        self._round_to_half_hour: Dict[int, int] = {}
        self._base_hour = 8.0   # Start experiments at 08:00
        self._base_day = 180    # Summer (day 180)

    def _map_round_to_time(self, round_num: int) -> tuple:
        """Map an FL round number to a simulated time.

        Each round is spaced 30 minutes apart in simulated time.
        This allows the carbon signal to vary realistically across rounds.

        Returns
        -------
        hour_of_day : float
        day_of_year : int
        half_hour_index : int
        """
        hh_idx = round_num  # 1 round = 1 half-hour period
        hour = (self._base_hour + hh_idx * 0.5) % 24
        day = self._base_day + (int(self._base_hour + hh_idx * 0.5)) // 24
        return hour, day, hh_idx

    def get_intensity(self, region: int, round_num: int) -> float:
        """Get carbon intensity for a region at a given round.

        Parameters
        ----------
        region : int
            FL region ID (0-based).
        round_num : int
            Current FL round.

        Returns
        -------
        ci : float
            Carbon intensity in gCO₂/kWh.
        """
        if self.source == "api" and self._api is not None:
            # Use real-time data (all regions at once, cached)
            regional = self._api.get_current_regional()
            return regional.get(region, 200.0)
        else:
            # Synthetic: map round to time
            hour, day, hh_idx = self._map_round_to_time(round_num)
            assert self._synthetic is not None
            return self._synthetic.get_intensity(region, hour, day, hh_idx)

    def get_normalized_intensity(self, region: int, round_num: int) -> float:
        """Get normalised carbon intensity ∈ [0, 1].

        0 = greenest possible, 1 = dirtiest possible.
        """
        ci = self.get_intensity(region, round_num)
        return min(1.0, max(0.0, ci / self.max_intensity))

    def get_renewable_signal(self, region: int, round_num: int) -> float:
        """Get renewable energy availability ∈ [0, 1].

        Inverse of normalised carbon intensity.
        1 = fully green, 0 = no renewables.
        """
        return 1.0 - self.get_normalized_intensity(region, round_num)

    def get_all_regional_intensities(self, round_num: int) -> Dict[int, float]:
        """Get carbon intensities for all FL regions at a given round.

        Returns
        -------
        intensities : Dict[int, float]
            Region ID → gCO₂/kWh.
        """
        if self.source == "api" and self._api is not None:
            return self._api.get_current_regional()
        else:
            hour, day, hh_idx = self._map_round_to_time(round_num)
            assert self._synthetic is not None
            return self._synthetic.get_regional_intensities(hour, day, hh_idx)

    def get_all_normalized_intensities(self, round_num: int) -> Dict[int, float]:
        """Get normalised intensities for all FL regions.

        Returns
        -------
        Dict[int, float]
            Region ID → normalised CI ∈ [0, 1].
        """
        raw = self.get_all_regional_intensities(round_num)
        return {
            region: min(1.0, max(0.0, ci / self.max_intensity))
            for region, ci in raw.items()
        }

    def get_all_renewable_signals(self, round_num: int) -> Dict[int, float]:
        """Get renewable energy signals for all FL regions.

        Returns
        -------
        Dict[int, float]
            Region ID → renewable signal ∈ [0, 1].
        """
        normalized = self.get_all_normalized_intensities(round_num)
        return {r: 1.0 - ci for r, ci in normalized.items()}

    def assign_client_regions(
        self,
        num_clients: int,
        seed: int = 42,
    ) -> Dict[int, int]:
        """Assign each client to a region (round-robin with shuffle).

        Returns
        -------
        client_regions : Dict[int, int]
            Client ID → region ID.
        """
        rng = random.Random(seed)
        regions = list(range(self.num_regions))
        assignments: Dict[int, int] = {}
        for cid in range(num_clients):
            assignments[cid] = regions[cid % len(regions)]
        return assignments
