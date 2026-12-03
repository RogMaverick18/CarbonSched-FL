"""
Scheduling Policies for the four experimental configurations.

    NoSchedulerPolicy:    Configs (a), (b) — no K8s scheduling involvement
    NaivePolicy:          Config (c)  — round-robin node assignment
    CarbonAwarePolicy:    Config (d)  — full CarbonSched-FL scheduling
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional

from loguru import logger

from scheduler.carbon_scheduler import CarbonAwareScheduler, SchedulingDecision
from carbon_data.carbon_signal import CarbonSignal


class NoSchedulerPolicy:
    """No K8s scheduling — pods run wherever default scheduler places them.

    Used by configs (a) FedZero and (b) CAMA-only.
    """

    def decide(self, pod_spec: Dict = None, **kwargs) -> SchedulingDecision:
        return SchedulingDecision(
            action="PASSTHROUGH",
            reason="No scheduler policy active",
        )

    def get_stats(self) -> Dict[str, Any]:
        return {"policy": "none", "decisions": 0}


class NaivePolicy:
    """Round-robin node assignment — no carbon awareness.

    Used by config (c) CAMA + naive K8s.
    Distributes pods evenly across worker nodes without considering
    carbon intensity.
    """

    def __init__(self, node_labels: Optional[List[str]] = None):
        self.node_labels = node_labels or [
            "region-solar", "region-wind", "region-mixed"
        ]
        self._cycle = itertools.cycle(self.node_labels)
        self.stats = {"total_decisions": 0, "decisions_per_node": {}}

    def decide(self, pod_spec: Dict = None, **kwargs) -> SchedulingDecision:
        target = next(self._cycle)
        self.stats["total_decisions"] += 1
        self.stats["decisions_per_node"][target] = (
            self.stats["decisions_per_node"].get(target, 0) + 1
        )
        return SchedulingDecision(
            action="SCHEDULE",
            target_region=target,
            target_node=target,
            reason=f"Naive round-robin → {target}",
            annotations={
                "carbonsched.fl/policy": "naive",
                "carbonsched.fl/node": target,
            },
        )

    def get_stats(self) -> Dict[str, Any]:
        return {"policy": "naive", **self.stats}


class CarbonAwarePolicy:
    """Full carbon-aware scheduling — CarbonSched-FL's core contribution.

    Used by config (d) CAMA + carbon-aware K8s.
    Delegates to the CarbonAwareScheduler for SCHEDULE/DEFER/RELOCATE
    decisions based on real-time carbon intensity data.
    """

    def __init__(
        self,
        carbon_signal: CarbonSignal,
        high_threshold: float = 400.0,
        low_threshold: float = 200.0,
    ):
        self.scheduler = CarbonAwareScheduler(
            carbon_signal=carbon_signal,
            high_threshold=high_threshold,
            low_threshold=low_threshold,
        )

    def decide(
        self,
        pod_spec: Dict = None,
        pod_region: str = "",
        round_num: int = 0,
        **kwargs,
    ) -> SchedulingDecision:
        return self.scheduler.make_decision(
            pod_region=pod_region,
            round_num=round_num,
        )

    def get_stats(self) -> Dict[str, Any]:
        return {"policy": "carbon_aware", **self.scheduler.get_stats()}


def create_policy(
    policy_name: str,
    carbon_signal: Optional[CarbonSignal] = None,
    high_threshold: float = 400.0,
    low_threshold: float = 200.0,
) -> NoSchedulerPolicy | NaivePolicy | CarbonAwarePolicy:
    """Factory for scheduling policies.

    Parameters
    ----------
    policy_name : str
        "none", "naive", or "carbon_aware"
    """
    if policy_name == "none":
        return NoSchedulerPolicy()
    elif policy_name == "naive":
        return NaivePolicy()
    elif policy_name == "carbon_aware":
        if carbon_signal is None:
            carbon_signal = CarbonSignal(source="synthetic")
        return CarbonAwarePolicy(
            carbon_signal=carbon_signal,
            high_threshold=high_threshold,
            low_threshold=low_threshold,
        )
    else:
        raise ValueError(f"Unknown scheduling policy: {policy_name}")
