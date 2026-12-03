"""
Realistic Synthetic Carbon Intensity Generator.

Generates half-hourly carbon intensity time series for 5 simulated
regions with distinct energy profiles.  Used as a fallback when the
UK Carbon Intensity API is unavailable (offline/CI environments).

Each region's intensity follows:
    CI(t) = base + diurnal(t) + seasonal(t) + noise(t)

Profiles:
    Region 0 — Solar-heavy:  low CI during daylight, high at night
    Region 1 — Wind-heavy:   variable, generally low
    Region 2 — Mixed:        moderate, small diurnal variation
    Region 3 — Gas-heavy:    moderate-high, stable
    Region 4 — Coal-heavy:   high baseline, peak during demand hours
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger


# ── Region profiles ─────────────────────────────────────────────────────

PROFILES = {
    0: {
        "name": "Solar-Heavy",
        "base_ci": 120.0,        # gCO₂/kWh base
        "diurnal_amplitude": 80.0,   # Day-night swing
        "diurnal_phase": 14.0,   # Peak at 14:00 (solar noon → lowest CI)
        "seasonal_amplitude": 30.0,
        "noise_std": 15.0,
        "wind_contribution": 0.1,
    },
    1: {
        "name": "Wind-Heavy",
        "base_ci": 100.0,
        "diurnal_amplitude": 20.0,
        "diurnal_phase": 12.0,
        "seasonal_amplitude": 40.0,   # Wind varies seasonally
        "noise_std": 35.0,            # Wind is variable
        "wind_contribution": 0.6,
    },
    2: {
        "name": "Mixed Renewables",
        "base_ci": 200.0,
        "diurnal_amplitude": 40.0,
        "diurnal_phase": 13.0,
        "seasonal_amplitude": 25.0,
        "noise_std": 20.0,
        "wind_contribution": 0.3,
    },
    3: {
        "name": "Gas-Heavy",
        "base_ci": 300.0,
        "diurnal_amplitude": 30.0,
        "diurnal_phase": 18.0,   # Peak demand (evening) = highest CI
        "seasonal_amplitude": 20.0,
        "noise_std": 15.0,
        "wind_contribution": 0.05,
    },
    4: {
        "name": "Coal-Heavy",
        "base_ci": 400.0,
        "diurnal_amplitude": 50.0,
        "diurnal_phase": 17.0,
        "seasonal_amplitude": 15.0,
        "noise_std": 20.0,
        "wind_contribution": 0.02,
    },
}


class SyntheticCarbonGenerator:
    """Generate realistic synthetic carbon intensity time series.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.
    num_regions : int
        Number of regions (default: 5).
    """

    def __init__(self, seed: int = 42, num_regions: int = 5):
        self.seed = seed
        self.num_regions = num_regions
        self._rng = np.random.default_rng(seed)

        # Pre-generate wind patterns (correlated across time, decorrelated
        # across regions) for realistic variability
        self._wind_patterns = self._generate_wind_patterns()

    def _generate_wind_patterns(self, hours: int = 8760) -> Dict[int, np.ndarray]:
        """Generate autocorrelated wind availability patterns."""
        patterns: Dict[int, np.ndarray] = {}
        for region in range(self.num_regions):
            # AR(1) process for temporal correlation
            ar_coeff = 0.95
            noise = self._rng.standard_normal(hours * 2)  # half-hourly
            pattern = np.zeros(hours * 2)
            pattern[0] = noise[0]
            for t in range(1, len(pattern)):
                pattern[t] = ar_coeff * pattern[t-1] + noise[t] * (1 - ar_coeff**2)**0.5

            # Normalise to [0, 1]
            pattern = (pattern - pattern.min()) / (pattern.max() - pattern.min() + 1e-8)
            patterns[region] = pattern
        return patterns

    def get_intensity(
        self,
        region: int,
        hour_of_day: float,
        day_of_year: int = 180,
        half_hour_index: int = 0,
    ) -> float:
        """Get carbon intensity for a specific region and time.

        Parameters
        ----------
        region : int
            Region ID (0–4).
        hour_of_day : float
            Hour of day (0.0–23.5).
        day_of_year : int
            Day of year (1–365) for seasonal effects.
        half_hour_index : int
            Global half-hour index for wind pattern lookup.

        Returns
        -------
        ci : float
            Carbon intensity in gCO₂/kWh.
        """
        if region not in PROFILES:
            region = region % self.num_regions

        p = PROFILES[region]

        # ── Base intensity ──
        ci = p["base_ci"]

        # ── Diurnal component ──
        # Solar regions: CI drops during daylight (inverted cosine)
        # Demand-driven: CI peaks during demand hours
        if p.get("diurnal_phase", 14) < 16:
            # Solar-like: lowest CI near solar noon
            diurnal = -p["diurnal_amplitude"] * math.cos(
                2 * math.pi * (hour_of_day - p["diurnal_phase"]) / 24
            )
        else:
            # Demand-driven: highest CI near peak demand
            diurnal = p["diurnal_amplitude"] * math.cos(
                2 * math.pi * (hour_of_day - p["diurnal_phase"]) / 24
            )
        ci += diurnal

        # ── Seasonal component ──
        # Summer has more solar → lower CI for solar regions
        # Winter has more wind → lower CI for wind regions
        seasonal_shift = p["seasonal_amplitude"] * math.cos(
            2 * math.pi * (day_of_year - 172) / 365  # Peak summer at day 172
        )
        if p["wind_contribution"] > 0.3:
            ci -= seasonal_shift  # Wind regions: lower CI in winter
        else:
            ci += seasonal_shift  # Other regions: lower CI in summer

        # ── Wind contribution ──
        if half_hour_index < len(self._wind_patterns.get(region, [])):
            wind_avail = self._wind_patterns[region][half_hour_index]
        else:
            wind_avail = self._rng.random()
        ci -= p["wind_contribution"] * wind_avail * p["base_ci"]

        # ── Random noise ──
        ci += self._rng.normal(0, p["noise_std"])

        # Clamp to realistic range
        return max(20.0, min(800.0, ci))

    def get_regional_intensities(
        self,
        hour_of_day: float,
        day_of_year: int = 180,
        half_hour_index: int = 0,
    ) -> Dict[int, float]:
        """Get intensities for all regions at a specific time.

        Returns
        -------
        intensities : Dict[int, float]
            Region ID → gCO₂/kWh.
        """
        return {
            region: self.get_intensity(region, hour_of_day, day_of_year, half_hour_index)
            for region in range(self.num_regions)
        }

    def generate_time_series(
        self,
        hours: int = 168,
        start_day: int = 180,
    ) -> Dict[int, List[Dict]]:
        """Generate a multi-day time series for all regions.

        Parameters
        ----------
        hours : int
            Duration in hours (default: 168 = 1 week).
        start_day : int
            Starting day of year.

        Returns
        -------
        series : Dict[int, List[Dict]]
            Region → list of {half_hour_index, hour, day, intensity}.
        """
        series: Dict[int, List[Dict]] = {r: [] for r in range(self.num_regions)}

        for hh_idx in range(hours * 2):  # Half-hourly
            hour = (hh_idx * 0.5) % 24
            day = start_day + hh_idx // 48

            for region in range(self.num_regions):
                ci = self.get_intensity(region, hour, day, hh_idx)
                series[region].append({
                    "half_hour_index": hh_idx,
                    "hour": hour,
                    "day": day,
                    "intensity": ci,
                })

        return series

    def get_max_intensity(self) -> float:
        """Approximate maximum intensity across all regions and times."""
        return 650.0  # Conservative upper bound
