"""
UK Carbon Intensity API Client.

Uses the free, open-access UK Carbon Intensity API (api.carbonintensity.org.uk)
which provides real-time and historical half-hourly carbon intensity data
for 14 DNO regions across Great Britain.  No authentication required.

We map 5 simulated FL regions to 5 real UK DNO regions:
    Region 0 (Solar-heavy)   → South West England
    Region 1 (Wind-heavy)    → North Scotland
    Region 2 (Mixed)         → East Midlands
    Region 3 (Gas-heavy)     → South East England  
    Region 4 (Coal-heavy)    → Yorkshire
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import requests
from loguru import logger


# ── Region mapping: FL region → UK DNO region ID ────────────────────────
# UK Carbon Intensity API region IDs (shortnames)
REGION_MAPPING: Dict[int, Dict[str, Any]] = {
    0: {"name": "South West England", "regionid": 13, "profile": "solar"},
    1: {"name": "North Scotland",     "regionid": 1,  "profile": "wind"},
    2: {"name": "East Midlands",      "regionid": 8,  "profile": "mixed"},
    3: {"name": "South East England", "regionid": 12, "profile": "gas"},
    4: {"name": "Yorkshire",          "regionid": 10, "profile": "coal"},
}

BASE_URL = "https://api.carbonintensity.org.uk"


class UKCarbonIntensityAPI:
    """Client for the UK Carbon Intensity API.

    Parameters
    ----------
    cache_size : int
        LRU cache size for API responses.
    timeout : int
        HTTP request timeout in seconds.
    """

    def __init__(self, cache_size: int = 1000, timeout: int = 10):
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/json",
            "User-Agent": "CarbonSched-FL/0.1",
        })
        self._cache: Dict[str, Tuple[float, Any]] = {}
        self._cache_ttl = 1800  # 30 minutes

    def _get(self, endpoint: str) -> Optional[Dict]:
        """Make a cached GET request to the API."""
        url = f"{BASE_URL}{endpoint}"

        # Check cache
        if url in self._cache:
            cached_time, cached_data = self._cache[url]
            if time.time() - cached_time < self._cache_ttl:
                return cached_data

        try:
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            self._cache[url] = (time.time(), data)
            return data
        except requests.RequestException as e:
            logger.warning(f"UK Carbon API request failed: {e}")
            return None

    def get_current_national(self) -> Optional[float]:
        """Get current national carbon intensity (gCO₂/kWh)."""
        data = self._get("/intensity")
        if data and "data" in data:
            items = data["data"]
            if items and "intensity" in items[0]:
                return float(items[0]["intensity"].get("actual", 0) or
                           items[0]["intensity"].get("forecast", 0))
        return None

    def get_current_regional(self) -> Dict[int, float]:
        """Get current carbon intensity for all mapped FL regions.

        Returns
        -------
        intensities : Dict[int, float]
            Mapping FL region_id → gCO₂/kWh.
        """
        data = self._get("/regional")
        if not data or "data" not in data:
            logger.warning("Regional data unavailable — using defaults")
            return self._get_default_intensities()

        intensities: Dict[int, float] = {}
        regional_data = data["data"]

        # The regional endpoint returns a list with a single item containing regions
        if isinstance(regional_data, list) and len(regional_data) > 0:
            regions = regional_data[0].get("regions", [])
        else:
            regions = []

        # Build lookup by region ID
        region_lookup: Dict[int, float] = {}
        for region in regions:
            rid = region.get("regionid", 0)
            intensity = region.get("intensity", {})
            ci = float(intensity.get("forecast", 0) or intensity.get("actual", 0) or 200)
            region_lookup[rid] = ci

        # Map FL regions to UK regions
        for fl_region, info in REGION_MAPPING.items():
            uk_rid = info["regionid"]
            intensities[fl_region] = region_lookup.get(uk_rid, 200.0)

        return intensities

    def get_historical(
        self,
        date_str: str,
    ) -> Dict[int, List[Dict[str, Any]]]:
        """Get historical half-hourly data for a specific date.

        Parameters
        ----------
        date_str : str
            Date in YYYY-MM-DD format.

        Returns
        -------
        regional_data : Dict[int, List[Dict]]
            FL region → list of {timestamp, intensity} records.
        """
        data = self._get(f"/regional/intensity/{date_str}T00:00Z/{date_str}T23:59Z")
        if not data or "data" not in data:
            return {}

        result: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(5)}

        for period in data.get("data", []):
            ts = period.get("from", "")
            for region in period.get("regions", []):
                rid = region.get("regionid", 0)
                ci = float(
                    region.get("intensity", {}).get("forecast", 200)
                    or 200
                )
                # Map to FL region if applicable
                for fl_region, info in REGION_MAPPING.items():
                    if info["regionid"] == rid:
                        result[fl_region].append({
                            "timestamp": ts,
                            "intensity": ci,
                        })

        return result

    def get_forecast(self, hours_ahead: int = 24) -> Dict[int, List[Dict[str, Any]]]:
        """Get forecasted carbon intensity for the next N hours.

        Returns
        -------
        forecasts : Dict[int, List[Dict]]
            FL region → list of {timestamp, intensity} forecasts.
        """
        now = datetime.utcnow()
        end = now + timedelta(hours=hours_ahead)
        endpoint = f"/regional/intensity/{now.isoformat()}Z/{end.isoformat()}Z"

        data = self._get(endpoint)
        if not data or "data" not in data:
            return {}

        result: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(5)}
        for period in data.get("data", []):
            ts = period.get("from", "")
            for region in period.get("regions", []):
                rid = region.get("regionid", 0)
                ci = float(
                    region.get("intensity", {}).get("forecast", 200)
                    or 200
                )
                for fl_region, info in REGION_MAPPING.items():
                    if info["regionid"] == rid:
                        result[fl_region].append({
                            "timestamp": ts,
                            "intensity": ci,
                        })

        return result

    def _get_default_intensities(self) -> Dict[int, float]:
        """Default intensities when API is unreachable."""
        return {
            0: 180.0,   # Solar region (low)
            1: 150.0,   # Wind region (low)
            2: 250.0,   # Mixed
            3: 300.0,   # Gas-heavy
            4: 380.0,   # Coal-heavy (high)
        }

    def is_available(self) -> bool:
        """Check if the API is reachable."""
        try:
            resp = self.session.get(
                f"{BASE_URL}/intensity", timeout=5
            )
            return resp.status_code == 200
        except requests.RequestException:
            return False
