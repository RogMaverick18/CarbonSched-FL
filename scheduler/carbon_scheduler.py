"""
Carbon-Aware Kubernetes Scheduler — Core scheduling logic.

Implements the scheduling decision engine that determines whether to
SCHEDULE, DEFER, or RELOCATE FL client pods based on real-time carbon
intensity data across regions.

Decision logic:
    1. If ALL regions exceed CI_HIGH → DEFER (temporal shifting)
    2. If client's region exceeds CI_LOW but greenest region is below
       → RELOCATE (spatial shifting)
    3. Otherwise → SCHEDULE to greenest available region

This runs inside the mutating admission webhook and intercepts pod
CREATE requests in the cama-fl namespace.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from loguru import logger

from carbon_data.carbon_signal import CarbonSignal


@dataclass
class SchedulingDecision:
    """Result of a scheduling decision."""
    action: str           # "SCHEDULE" | "DEFER" | "RELOCATE" | "PASSTHROUGH"
    target_region: str = ""
    target_node: str = ""
    reason: str = ""
    carbon_intensity: float = 0.0
    latency_ms: float = 0.0
    annotations: Dict[str, str] = field(default_factory=dict)


class CarbonAwareScheduler:
    """Carbon-aware pod scheduling engine.

    Parameters
    ----------
    carbon_signal : CarbonSignal
        Unified carbon data interface.
    high_threshold : float
        gCO₂/kWh — defer ALL training if min CI exceeds this.
    low_threshold : float
        gCO₂/kWh — full scheduling below this level.
    region_node_map : dict
        Mapping region name → K8s node label value.
    """

    def __init__(
        self,
        carbon_signal: CarbonSignal,
        high_threshold: float = 400.0,
        low_threshold: float = 200.0,
        region_node_map: Optional[Dict[str, str]] = None,
    ):
        self.carbon_signal = carbon_signal
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.region_node_map = region_node_map or {
            "region-solar": "region-solar",
            "region-wind": "region-wind",
            "region-mixed": "region-mixed",
        }

        # Scheduling statistics
        self.stats = {
            "total_decisions": 0,
            "scheduled": 0,
            "deferred": 0,
            "relocated": 0,
            "total_latency_ms": 0.0,
        }

        # Map region names to IDs for carbon signal lookup
        self._region_name_to_id = {
            "region-solar": 0,
            "region-wind": 1,
            "region-mixed": 2,
            "region-gas": 3,
            "region-coal": 4,
        }

    def make_decision(
        self,
        pod_region: str = "",
        round_num: int = 0,
    ) -> SchedulingDecision:
        """Make a scheduling decision for a client pod.

        Parameters
        ----------
        pod_region : str
            The region label of the pod's current/default node.
        round_num : int
            Current FL round (for carbon signal lookup).

        Returns
        -------
        decision : SchedulingDecision
        """
        start = time.monotonic()
        self.stats["total_decisions"] += 1

        # ── Get current CI for all regions ──
        intensities = self.carbon_signal.get_all_regional_intensities(round_num)

        # Map region names to intensities
        region_cis: Dict[str, float] = {}
        for name, rid in self._region_name_to_id.items():
            if rid in intensities:
                region_cis[name] = intensities[rid]

        if not region_cis:
            latency = (time.monotonic() - start) * 1000
            self.stats["scheduled"] += 1
            self.stats["total_latency_ms"] += latency
            return SchedulingDecision(
                action="SCHEDULE",
                reason="No CI data available — defaulting to schedule",
                latency_ms=latency,
            )

        min_ci = min(region_cis.values())
        greenest_region = min(region_cis, key=region_cis.get)
        pod_ci = region_cis.get(pod_region, min_ci)

        # ── Decision logic ──

        # 1. All regions dirty → DEFER
        if min_ci > self.high_threshold:
            latency = (time.monotonic() - start) * 1000
            self.stats["deferred"] += 1
            self.stats["total_latency_ms"] += latency
            logger.info(
                f"DEFER: All regions > {self.high_threshold} gCO₂/kWh "
                f"(min={min_ci:.0f})"
            )
            return SchedulingDecision(
                action="DEFER",
                reason=f"All regions exceed {self.high_threshold} gCO₂/kWh",
                carbon_intensity=min_ci,
                latency_ms=latency,
                annotations={
                    "carbonsched.fl/action": "deferred",
                    "carbonsched.fl/min-ci": str(min_ci),
                },
            )

        # 2. Pod's region is dirty but greener region exists → RELOCATE
        if pod_region and pod_ci > self.low_threshold and min_ci < pod_ci:
            latency = (time.monotonic() - start) * 1000
            self.stats["relocated"] += 1
            self.stats["total_latency_ms"] += latency
            target_node = self.region_node_map.get(greenest_region, greenest_region)
            logger.info(
                f"RELOCATE: {pod_region} ({pod_ci:.0f}) → "
                f"{greenest_region} ({min_ci:.0f})"
            )
            return SchedulingDecision(
                action="RELOCATE",
                target_region=greenest_region,
                target_node=target_node,
                reason=f"Relocated from {pod_region} to {greenest_region}",
                carbon_intensity=min_ci,
                latency_ms=latency,
                annotations={
                    "carbonsched.fl/action": "relocated",
                    "carbonsched.fl/from-region": pod_region,
                    "carbonsched.fl/to-region": greenest_region,
                    "carbonsched.fl/ci-before": str(pod_ci),
                    "carbonsched.fl/ci-after": str(min_ci),
                },
            )

        # 3. Normal scheduling → route to greenest region
        latency = (time.monotonic() - start) * 1000
        self.stats["scheduled"] += 1
        self.stats["total_latency_ms"] += latency
        target_node = self.region_node_map.get(greenest_region, greenest_region)

        return SchedulingDecision(
            action="SCHEDULE",
            target_region=greenest_region,
            target_node=target_node,
            reason=f"Scheduled to {greenest_region} (CI={min_ci:.0f})",
            carbon_intensity=min_ci,
            latency_ms=latency,
            annotations={
                "carbonsched.fl/action": "scheduled",
                "carbonsched.fl/region": greenest_region,
                "carbonsched.fl/ci": str(min_ci),
            },
        )

    def get_stats(self) -> Dict[str, Any]:
        """Get scheduling statistics."""
        total = self.stats["total_decisions"]
        avg_latency = (
            self.stats["total_latency_ms"] / total
            if total > 0 else 0.0
        )
        return {
            **self.stats,
            "avg_latency_ms": avg_latency,
            "deferral_rate": (
                self.stats["deferred"] / total if total > 0 else 0.0
            ),
            "relocation_rate": (
                self.stats["relocated"] / total if total > 0 else 0.0
            ),
        }
