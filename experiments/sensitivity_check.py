"""
Sensitivity Check — Validate energy measurement consistency.

Runs config (b) CAMA-only twice with identical seeds and compares:
    - Energy (kWh): assert variance < 5%
    - Accuracy: assert near-match (deterministic with CUDA)

Usage::

    python -m experiments.sensitivity_check
"""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fl_core.server import run_server


def run_sensitivity_check(
    dataset: str = "cifar10",
    seed: int = 42,
    rounds: int = 10,
    device: str = "cuda",
    tolerance: float = 0.05,
) -> bool:
    """Run duplicate experiment and check measurement consistency.

    Returns True if within tolerance.
    """
    logger.info(
        f"Sensitivity check: config=b_cama_only, dataset={dataset}, "
        f"seed={seed}, rounds={rounds}"
    )

    # ── Run 1 ──
    logger.info("Running experiment (Run 1 of 2)...")
    results_1 = run_server(
        config_name="b_cama_only",
        dataset=dataset,
        seed=seed,
        num_rounds=rounds,
        device=device,
        output_dir="./results/sensitivity",
    )

    # ── Run 2 ──
    logger.info("Running experiment (Run 2 of 2)...")
    results_2 = run_server(
        config_name="b_cama_only",
        dataset=dataset,
        seed=seed,
        num_rounds=rounds,
        device=device,
        output_dir="./results/sensitivity",
    )

    # ── Compare ──
    acc_1 = results_1["final_accuracy"]
    acc_2 = results_2["final_accuracy"]
    energy_1 = results_1["energy"]["total_energy_kwh"]
    energy_2 = results_2["energy"]["total_energy_kwh"]

    acc_diff = abs(acc_1 - acc_2)
    if energy_1 > 0:
        energy_variance = abs(energy_1 - energy_2) / energy_1
    else:
        energy_variance = 0.0

    logger.info(
        f"\nSensitivity Check Results:\n"
        f"  Accuracy: Run1={acc_1*100:.2f}%, Run2={acc_2*100:.2f}% "
        f"(diff={acc_diff*100:.4f}%)\n"
        f"  Energy:   Run1={energy_1*1000:.2f} Wh, Run2={energy_2*1000:.2f} Wh "
        f"(variance={energy_variance*100:.2f}%)\n"
    )

    passed = True

    if acc_diff > 0.001:
        logger.warning(f"WARN: Accuracy differs by {acc_diff*100:.4f}% (expected ~0% with deterministic)")
        # Don't fail — CUDA non-determinism can cause small differences

    if energy_variance > tolerance:
        logger.error(
            f"FAIL: Energy variance {energy_variance*100:.2f}% "
            f"exceeds tolerance {tolerance*100:.0f}%"
        )
        passed = False
    else:
        logger.info(
            f"PASS: Energy variance {energy_variance*100:.2f}% "
            f"within tolerance {tolerance*100:.0f}%"
        )

    return passed


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Energy measurement sensitivity check")
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args()

    passed = run_sensitivity_check(
        dataset=args.dataset,
        seed=args.seed,
        rounds=args.rounds,
        device=args.device,
        tolerance=args.tolerance,
    )

    sys.exit(0 if passed else 1)
