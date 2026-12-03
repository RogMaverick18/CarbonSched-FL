"""
Energy Tracking and Carbon-Adjusted Metrics for CarbonSched-FL.

Wraps CodeCarbon's EmissionsTracker to provide:
    - Per-round and cumulative energy tracking (kWh)
    - Carbon emissions estimation (gCO₂eq)
    - Novel metric: Carbon-Adjusted Accuracy Per kWh (CAAPKWH)

CAAPKWH = accuracy × (1 - CI_normalized) / energy_kWh

This metric rewards:
    ✓ High accuracy
    ✓ Low energy consumption
    ✓ Training during low-carbon windows
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from loguru import logger

try:
    from codecarbon import EmissionsTracker, OfflineEmissionsTracker
    HAS_CODECARBON = True
except ImportError:
    HAS_CODECARBON = False
    logger.warning(
        "CodeCarbon not installed — using time-based energy estimation fallback"
    )


@dataclass
class RoundEnergyRecord:
    """Energy record for a single FL round."""
    round_num: int
    energy_kwh: float
    duration_seconds: float
    carbon_intensity_gco2: float = 0.0
    carbon_emissions_gco2: float = 0.0


@dataclass
class ExperimentEnergyLog:
    """Aggregate energy log for an entire experiment."""
    experiment_name: str
    config_name: str
    seed: int
    rounds: List[RoundEnergyRecord] = field(default_factory=list)

    @property
    def total_energy_kwh(self) -> float:
        return sum(r.energy_kwh for r in self.rounds)

    @property
    def total_carbon_gco2(self) -> float:
        return sum(r.carbon_emissions_gco2 for r in self.rounds)

    @property
    def total_duration_seconds(self) -> float:
        return sum(r.duration_seconds for r in self.rounds)

    @property
    def avg_carbon_intensity(self) -> float:
        if not self.rounds:
            return 0.0
        return sum(r.carbon_intensity_gco2 for r in self.rounds) / len(self.rounds)


class EnergyTracker:
    """Energy and carbon tracking wrapper (CPU-only).

    Parameters
    ----------
    experiment_name : str
        Name of the experiment run.
    config_name : str
        Configuration identifier (e.g., "c_cama_only").
    seed : int
        Random seed for this run.
    output_dir : str
        Directory for CodeCarbon output files.
    use_codecarbon : bool
        If True, use CodeCarbon for real power measurement.
        If False (or not installed), use time-based estimation.
    estimated_cpu_power_w : float
        Estimated CPU power draw in watts (fallback for estimation).
        Default 50W for Azure E4as_v4 (AMD EPYC share).
    """

    def __init__(
        self,
        experiment_name: str = "experiment",
        config_name: str = "config",
        seed: int = 42,
        output_dir: str = "./results/raw",
        use_codecarbon: bool = True,
        estimated_cpu_power_w: float = 50.0,
    ):
        self.experiment_name = experiment_name
        self.config_name = config_name
        self.seed = seed
        self.output_dir = output_dir
        self.use_codecarbon = use_codecarbon and HAS_CODECARBON
        self.estimated_cpu_power_w = estimated_cpu_power_w

        self.log = ExperimentEnergyLog(
            experiment_name=experiment_name,
            config_name=config_name,
            seed=seed,
        )

        # Main tracker for cumulative measurement
        self._tracker: Optional[EmissionsTracker] = None
        self._round_start_time: float = 0.0
        self._round_start_energy: float = 0.0

        if self.use_codecarbon:
            os.makedirs(output_dir, exist_ok=True)
            try:
                self._tracker = EmissionsTracker(
                    project_name=f"{experiment_name}_{config_name}_seed{seed}",
                    output_dir=output_dir,
                    measure_power_secs=15,
                    log_level="warning",
                    save_to_file=True,
                )
            except Exception as e:
                logger.warning(f"CodeCarbon init failed: {e} — using fallback")
                self.use_codecarbon = False
                self._tracker = None

    def start(self) -> None:
        """Start tracking the entire experiment."""
        if self._tracker is not None:
            try:
                self._tracker.start()
            except Exception as e:
                logger.warning(f"CodeCarbon start failed: {e}")
                self.use_codecarbon = False

    def stop(self) -> float:
        """Stop tracking and return total emissions (kg CO₂)."""
        if self._tracker is not None:
            try:
                emissions = self._tracker.stop()
                return float(emissions) if emissions is not None else 0.0
            except Exception as e:
                logger.warning(f"CodeCarbon stop failed: {e}")
        return 0.0

    @contextmanager
    def track_round(self, round_num: int, carbon_intensity_gco2: float = 0.0):
        """Context manager for per-round energy tracking.

        Usage::

            with tracker.track_round(round_num=5, carbon_intensity_gco2=350.0):
                # ... training code ...
        """
        start_time = time.time()
        start_energy = self._get_cumulative_energy()

        yield

        duration = time.time() - start_time
        end_energy = self._get_cumulative_energy()

        if self.use_codecarbon and end_energy > start_energy:
            round_energy = end_energy - start_energy
        else:
            # Fallback: estimate energy from duration and CPU power
            # E = P × t, convert W·s to kWh
            round_energy = (self.estimated_cpu_power_w * duration) / 3_600_000

        carbon_emissions = round_energy * carbon_intensity_gco2  # kWh × gCO₂/kWh

        record = RoundEnergyRecord(
            round_num=round_num,
            energy_kwh=round_energy,
            duration_seconds=duration,
            carbon_intensity_gco2=carbon_intensity_gco2,
            carbon_emissions_gco2=carbon_emissions,
        )
        self.log.rounds.append(record)

        logger.debug(
            f"Round {round_num}: {duration:.1f}s, "
            f"{round_energy*1000:.2f} Wh, "
            f"CI={carbon_intensity_gco2:.0f} gCO₂/kWh"
        )

    def _get_cumulative_energy(self) -> float:
        """Get cumulative energy from CodeCarbon (kWh)."""
        if self._tracker is not None:
            try:
                # Access the internal energy counter
                if hasattr(self._tracker, '_total_energy'):
                    return self._tracker._total_energy.kWh
            except Exception:
                pass
        return 0.0

    def get_total_energy_kwh(self) -> float:
        """Total energy consumed across all tracked rounds."""
        return self.log.total_energy_kwh

    def get_total_carbon_gco2(self) -> float:
        """Total carbon emissions across all tracked rounds."""
        return self.log.total_carbon_gco2

    def compute_caapkwh(
        self,
        accuracy: float,
        avg_ci_normalized: float,
    ) -> float:
        """Compute Carbon-Adjusted Accuracy Per kWh.

        CAAPKWH = accuracy × (1 - CI_normalized) / energy_kWh

        Parameters
        ----------
        accuracy : float ∈ [0, 1]
            Final test accuracy.
        avg_ci_normalized : float ∈ [0, 1]
            Average normalised carbon intensity across training
            (0 = all green, 1 = all dirty).

        Returns
        -------
        caapkwh : float
            Higher is better.
        """
        total_kwh = self.get_total_energy_kwh()
        if total_kwh <= 0:
            return float('inf')
        return accuracy * (1.0 - avg_ci_normalized) / total_kwh

    def get_per_round_data(self) -> List[Dict]:
        """Get per-round energy data as a list of dicts (for JSON export)."""
        return [
            {
                "round": r.round_num,
                "energy_kwh": r.energy_kwh,
                "duration_s": r.duration_seconds,
                "carbon_intensity_gco2_kwh": r.carbon_intensity_gco2,
                "carbon_emissions_gco2": r.carbon_emissions_gco2,
            }
            for r in self.log.rounds
        ]

    def get_summary(self, accuracy: float = 0.0, avg_ci_normalized: float = 0.0) -> Dict:
        """Get experiment energy summary as a dict."""
        caapkwh = self.compute_caapkwh(accuracy, avg_ci_normalized) if accuracy > 0 else 0.0
        return {
            "experiment_name": self.experiment_name,
            "config_name": self.config_name,
            "seed": self.seed,
            "total_energy_kwh": self.get_total_energy_kwh(),
            "total_carbon_gco2": self.get_total_carbon_gco2(),
            "total_duration_s": self.log.total_duration_seconds,
            "avg_carbon_intensity": self.log.avg_carbon_intensity,
            "num_rounds_tracked": len(self.log.rounds),
            "caapkwh": caapkwh,
        }
