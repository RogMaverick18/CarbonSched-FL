"""
Mutating Admission Webhook — Intercepts FL client pod creation in K8s.

This webhook runs as a Deployment inside the K8s cluster and intercepts
CREATE requests for pods with label ``app=fl-client`` in the ``cama-fl``
namespace.  Based on the scheduling policy, it:

    1. Injects ``nodeSelector`` labels to route pods to low-carbon nodes
    2. Adds carbon-intensity annotations for observability
    3. Rejects pod creation (returns DENY) if carbon intensity is too high
       (the FL server will retry later — temporal shifting)
"""

from __future__ import annotations

import base64
import copy
import json
from typing import Any, Dict, Optional

from loguru import logger

from scheduler.carbon_scheduler import CarbonAwareScheduler, SchedulingDecision
from carbon_data.carbon_signal import CarbonSignal


class AdmissionController:
    """Mutating Admission Controller for carbon-aware pod scheduling.

    Parameters
    ----------
    carbon_signal : CarbonSignal
        Carbon data interface.
    high_threshold : float
        CI above which pods are rejected (gCO₂/kWh).
    low_threshold : float
        CI below which pods are scheduled normally.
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

    def review(self, admission_request: Dict[str, Any]) -> Dict[str, Any]:
        """Process an AdmissionReview request.

        Parameters
        ----------
        admission_request : dict
            Kubernetes AdmissionReview object.

        Returns
        -------
        admission_response : dict
            AdmissionReview response with patches.
        """
        request = admission_request.get("request", {})
        uid = request.get("uid", "unknown")
        pod_spec = request.get("object", {})

        # Extract pod metadata
        labels = pod_spec.get("metadata", {}).get("labels", {})
        pod_region = labels.get("carbon-region", "")
        round_num = int(labels.get("round", "0"))

        # Skip if not an FL client pod
        if labels.get("app") != "fl-client":
            return self._allow(uid, "Not an FL client pod — passing through")

        logger.info(
            f"Reviewing pod: region={pod_region}, round={round_num}"
        )

        # ── Make scheduling decision ──
        decision = self.scheduler.make_decision(
            pod_region=pod_region,
            round_num=round_num,
        )

        if decision.action == "DEFER":
            return self._deny(uid, decision.reason)

        elif decision.action == "RELOCATE" or decision.action == "SCHEDULE":
            patches = []

            # Inject nodeSelector to route to target region
            if decision.target_node:
                patches.append({
                    "op": "add",
                    "path": "/spec/nodeSelector",
                    "value": {"carbon-region": decision.target_node},
                })

            # Add carbon annotations
            for key, value in decision.annotations.items():
                safe_key = key.replace("/", "~1")
                patches.append({
                    "op": "add",
                    "path": f"/metadata/annotations/{safe_key}",
                    "value": value,
                })

            return self._allow_with_patches(uid, patches, decision.reason)

        else:
            return self._allow(uid, "Passthrough — no action needed")

    def _allow(self, uid: str, message: str = "") -> Dict[str, Any]:
        """Allow the pod without modifications."""
        return {
            "apiVersion": "admission.k8s.io/v1",
            "kind": "AdmissionReview",
            "response": {
                "uid": uid,
                "allowed": True,
                "status": {"message": message},
            },
        }

    def _deny(self, uid: str, reason: str) -> Dict[str, Any]:
        """Deny the pod creation (triggers retry/deferral)."""
        logger.warning(f"DENYING pod {uid}: {reason}")
        return {
            "apiVersion": "admission.k8s.io/v1",
            "kind": "AdmissionReview",
            "response": {
                "uid": uid,
                "allowed": False,
                "status": {
                    "code": 429,  # Too Many Requests → retry later
                    "message": f"Carbon-aware deferral: {reason}",
                },
            },
        }

    def _allow_with_patches(
        self,
        uid: str,
        patches: list,
        message: str = "",
    ) -> Dict[str, Any]:
        """Allow the pod with JSON Patch mutations."""
        patch_json = json.dumps(patches)
        patch_b64 = base64.b64encode(patch_json.encode()).decode()

        return {
            "apiVersion": "admission.k8s.io/v1",
            "kind": "AdmissionReview",
            "response": {
                "uid": uid,
                "allowed": True,
                "patchType": "JSONPatch",
                "patch": patch_b64,
                "status": {"message": message},
            },
        }

    def get_stats(self) -> Dict[str, Any]:
        """Get admission controller statistics."""
        return self.scheduler.get_stats()
