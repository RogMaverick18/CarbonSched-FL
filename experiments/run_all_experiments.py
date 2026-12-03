"""
Run All Experiments — Execute all 4 configs × 5 seeds × 2 datasets.

Total: 40 experiment runs + 2 sensitivity check runs = 42 runs.

Usage::

    python -m experiments.run_all_experiments
    python -m experiments.run_all_experiments --rounds 60 --device cpu
    python -m experiments.run_all_experiments --configs c_cama_only e_carbonsched_fl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from loguru import logger

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fl_core.config import EXPERIMENT_SEEDS
from fl_core.server import run_server


CONFIGS = [
    "a_fedavg",
    "b_fedzero",
    "c_cama_only",
    "d_cama_naive_k8s",
    "e_carbonsched_fl",
]

DATASETS = ["cifar10", "mnist"]


def run_all_experiments(
    configs: list[str] | None = None,
    datasets: list[str] | None = None,
    seeds: list[int] | None = None,
    num_rounds: int = 60,
    device: str = "cuda",
    data_dir: str = "./data",
    output_dir: str = "./results/raw",
) -> None:
    """Run all experiment configurations."""
    configs = configs or CONFIGS
    datasets = datasets or DATASETS
    seeds = seeds or EXPERIMENT_SEEDS

    total_runs = len(configs) * len(datasets) * len(seeds)
    completed = 0
    failed = 0
    start_time = time.time()

    logger.info(
        f"Starting {total_runs} experiment runs: "
        f"{len(configs)} configs × {len(datasets)} datasets × {len(seeds)} seeds"
    )

    results_summary = []

    for dataset in datasets:
        for config in configs:
            for seed in seeds:
                run_name = f"{config}_{dataset}_seed{seed}"
                completed += 1

                logger.info(
                    f"\n{'='*60}\n"
                    f"Run {completed}/{total_runs}: {run_name}\n"
                    f"{'='*60}"
                )

                try:
                    results = run_server(
                        config_name=config,
                        dataset=dataset,
                        seed=seed,
                        num_rounds=num_rounds,
                        device=device,
                        data_dir=data_dir,
                        output_dir=output_dir,
                    )

                    results_summary.append({
                        "run_name": run_name,
                        "config": config,
                        "dataset": dataset,
                        "seed": seed,
                        "final_accuracy": results["final_accuracy"],
                        "best_accuracy": results["best_accuracy"],
                        "total_energy_kwh": results["energy"]["total_energy_kwh"],
                        "caapkwh": results["energy"].get("caapkwh", 0),
                        "status": "completed",
                    })

                    logger.info(
                        f"✓ {run_name}: acc={results['final_accuracy']*100:.2f}%, "
                        f"energy={results['energy']['total_energy_kwh']*1000:.1f} Wh"
                    )

                except Exception as e:
                    failed += 1
                    logger.error(f"✗ {run_name} FAILED: {e}")
                    results_summary.append({
                        "run_name": run_name,
                        "config": config,
                        "dataset": dataset,
                        "seed": seed,
                        "status": "failed",
                        "error": str(e),
                    })

    # ── Save summary ──
    elapsed = time.time() - start_time
    summary_path = Path(output_dir) / "experiments_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump({
            "total_runs": total_runs,
            "completed": completed - failed,
            "failed": failed,
            "elapsed_seconds": elapsed,
            "runs": results_summary,
        }, f, indent=2)

    logger.info(
        f"\n{'='*60}\n"
        f"ALL EXPERIMENTS COMPLETE\n"
        f"  Total: {total_runs} | Completed: {completed-failed} | Failed: {failed}\n"
        f"  Elapsed: {elapsed/3600:.1f} hours\n"
        f"  Summary: {summary_path}\n"
        f"{'='*60}"
    )

    # ── Auto-generate results ──
    if failed == 0:
        logger.info("Generating plots and tables...")
        import sys
        sys.argv = [sys.argv[0]]
        from scripts.generate_results import main as generate_results_main
        generate_results_main()

def main():
    parser = argparse.ArgumentParser(
        description="Run all CarbonSched-FL experiments"
    )
    parser.add_argument(
        "--configs", nargs="+", default=None,
        choices=CONFIGS,
        help="Configs to run (default: all 4)",
    )
    parser.add_argument(
        "--datasets", nargs="+", default=None,
        choices=DATASETS,
        help="Datasets to use (default: both)",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=None,
        help="Seeds to use (default: 3 seeds)",
    )
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./results/raw")

    args = parser.parse_args()

    run_all_experiments(
        configs=args.configs,
        datasets=args.datasets,
        seeds=args.seeds,
        num_rounds=args.rounds,
        device=args.device,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
