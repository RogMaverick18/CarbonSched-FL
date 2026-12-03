"""
FastAPI Webhook Server for the Carbon-Aware Admission Controller.

Serves the MutatingWebhookConfiguration endpoints:
    POST /mutate  — AdmissionReview handler
    GET  /healthz — Liveness probe
    GET  /metrics — Scheduling statistics (Prometheus-compatible)

Runs with TLS (required by K8s admission webhooks).
"""

from __future__ import annotations

import os
from typing import Any, Dict

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from loguru import logger

from scheduler.admission_controller import AdmissionController
from carbon_data.carbon_signal import CarbonSignal

# ── Application setup ──
app = FastAPI(
    title="CarbonSched-FL Webhook",
    description="Carbon-aware admission controller for FL client pods",
    version="0.1.0",
)

# ── Global admission controller (initialised at startup) ──
_controller: AdmissionController | None = None


@app.on_event("startup")
async def startup():
    """Initialise the admission controller on server startup."""
    global _controller

    carbon_source = os.environ.get("CARBON_SOURCE", "synthetic")
    high_threshold = float(os.environ.get("CI_HIGH_THRESHOLD", "400"))
    low_threshold = float(os.environ.get("CI_LOW_THRESHOLD", "200"))

    carbon_signal = CarbonSignal(source=carbon_source)
    _controller = AdmissionController(
        carbon_signal=carbon_signal,
        high_threshold=high_threshold,
        low_threshold=low_threshold,
    )
    logger.info(
        f"Webhook server started: source={carbon_source}, "
        f"high={high_threshold}, low={low_threshold}"
    )


@app.post("/mutate")
async def mutate(request: Request) -> JSONResponse:
    """Handle MutatingAdmissionWebhook requests."""
    body = await request.json()
    logger.debug(f"Received admission review: {body.get('request', {}).get('uid', 'N/A')}")

    if _controller is None:
        return JSONResponse(
            status_code=500,
            content={"error": "Admission controller not initialised"},
        )

    response = _controller.review(body)
    return JSONResponse(content=response)


@app.post("/validate")
async def validate(request: Request) -> JSONResponse:
    """Handle ValidatingAdmissionWebhook requests (no-op, always allow)."""
    body = await request.json()
    uid = body.get("request", {}).get("uid", "unknown")

    return JSONResponse(content={
        "apiVersion": "admission.k8s.io/v1",
        "kind": "AdmissionReview",
        "response": {
            "uid": uid,
            "allowed": True,
        },
    })


@app.get("/healthz")
async def healthz() -> Dict[str, str]:
    """Liveness/readiness probe."""
    return {"status": "healthy"}


@app.get("/metrics")
async def metrics() -> Dict[str, Any]:
    """Scheduling statistics endpoint."""
    if _controller is None:
        return {"error": "Controller not initialised"}
    return _controller.get_stats()


if __name__ == "__main__":
    import uvicorn

    cert_file = os.environ.get("TLS_CERT_FILE", "/certs/tls.crt")
    key_file = os.environ.get("TLS_KEY_FILE", "/certs/tls.key")

    ssl_kwargs = {}
    if os.path.exists(cert_file) and os.path.exists(key_file):
        ssl_kwargs = {
            "ssl_certfile": cert_file,
            "ssl_keyfile": key_file,
        }
        logger.info("TLS enabled")
    else:
        logger.warning("TLS certs not found — running without TLS")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("WEBHOOK_PORT", "8443")),
        **ssl_kwargs,
    )
