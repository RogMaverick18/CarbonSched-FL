"""
Experiment Runner — Execute a single CarbonSched-FL experiment.

Usage::

    python -m experiments.run_experiment \\
        --config d_carbonsched_fl \\
        --dataset cifar10 \\
        --seed 42 \\
        --rounds 100

This runs the FL server in standalone mode (no K8s) which is the
primary execution path for experiments.  All four configs (a–d) are
supported.  Results are saved to ``results/raw/{name}.json``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from loguru import logger

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fl_core.server import run_server


def main():
    parser = argparse.ArgumentParser(
        description="CarbonSched-FL Experiment Runner"
    )
    parser.add_argument(
        "--config", type=str, required=True,
        choices=[
            "a_fedavg", "a_fedprox", "b_fedzero", "c_cama_only",
            "d_cama_naive_k8s", "e_carbonsched_fl", "e_carbonsched_algo",
        ],
        help="Experiment configuration to run",
    )
    parser.add_argument(
        "--dataset", type=str, default="cifar10",
        choices=["cifar10", "mnist"],
        help="Dataset to use",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--rounds", type=int, default=100,
        help="Number of FL rounds",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Training device (cuda/cpu)",
    )
    parser.add_argument(
        "--data-dir", type=str, default="./data",
        help="Dataset download directory",
    )
    parser.add_argument(
        "--output-dir", type=str, default="./results/raw",
        help="Results output directory",
    )

    args = parser.parse_args()

    # Auto-detect CUDA
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available — falling back to CPU")
        device = "cpu"

    logger.info(f"Running experiment: config={args.config}, dataset={args.dataset}, "
                f"seed={args.seed}, rounds={args.rounds}, device={device}")

    results = run_server(
        config_name=args.config,
        dataset=args.dataset,
        seed=args.seed,
        num_rounds=args.rounds,
        device=device,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )

    logger.info(
        f"Experiment complete: {args.config} | "
        f"Final accuracy: {results['final_accuracy']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
