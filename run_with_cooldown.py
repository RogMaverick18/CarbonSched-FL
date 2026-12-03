"""
Hardware-Thermally-Stabilized Experiment Suite for CarbonSched-FL.

Runs experiments sequentially with active GPU thermal stabilization between runs
to negate hardware performance degradation / thermal throttling during prolonged usage.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

import torch
from loguru import logger

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from fl_core.config import EXPERIMENT_SEEDS
from fl_core.server import run_server

ALL_CONFIGS = [
    "a_fedavg",
    "a_fedprox",
    "b_fedzero",
    "c_cama_only",
    "d_cama_naive_k8s",
    "e_carbonsched_algo",
    "e_carbonsched_fl",
]

DEFAULT_DATASETS = ["cifar10", "mnist"]


def get_gpu_temperature() -> Optional[float]:
    """Query GPU temperature in Celsius using nvidia-smi."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0:
            return float(res.stdout.strip())
    except Exception:
        pass
    return None


def active_thermal_cooldown(
    target_temp_c: float = 46.0,
    max_wait_s: int = 150,
    min_wait_s: int = 25,
    fixed_seconds: Optional[int] = None,
) -> None:
    """Active GPU thermal cooldown.

    Monitors GPU temperature until it drops below target_temp_c or max_wait_s is reached.
    This guarantees every experiment starts under uniform thermal conditions without
    wasting hours on static timers.
    """
    if fixed_seconds is not None and fixed_seconds > 0:
        logger.info(f"Cooling down for fixed {fixed_seconds}s to reset thermal state...")
        time.sleep(fixed_seconds)
        return

    current_temp = get_gpu_temperature()
    if current_temp is None:
        logger.info(f"GPU temperature not available via nvidia-smi — cooling down for {min_wait_s}s...")
        time.sleep(min_wait_s)
        return

    logger.info(
        f"Active Thermal Cooldown: Current GPU temp = {current_temp:.1f}°C "
        f"(Target: ≤{target_temp_c:.1f}°C, Min wait: {min_wait_s}s, Max wait: {max_wait_s}s)"
    )

    start = time.time()
    while time.time() - start < max_wait_s:
        elapsed = time.time() - start
        temp = get_gpu_temperature()
        if temp is not None and temp <= target_temp_c and elapsed >= min_wait_s:
            logger.info(f"GPU temperature stabilized at {temp:.1f}°C after {int(elapsed)}s.")
            return
        time.sleep(5)

    final_temp = get_gpu_temperature()
    logger.info(
        f"Cooldown timeout reached ({max_wait_s}s). GPU at "
        f"{final_temp if final_temp is not None else 'unknown'}°C. Proceeding with run."
    )


def run_all_with_cooldown(
    configs: Optional[List[str]] = None,
    datasets: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    num_rounds: int = 60,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    data_dir: str = "./data",
    output_dir: str = "./results/raw_cooldown",
    target_temp_c: float = 46.0,
    max_cooldown_s: int = 150,
    min_cooldown_s: int = 25,
    fixed_cooldown_s: Optional[int] = None,
) -> None:
    configs = configs or ALL_CONFIGS
    datasets = datasets or DEFAULT_DATASETS
    seeds = seeds or EXPERIMENT_SEEDS

    total_runs = len(configs) * len(datasets) * len(seeds)
    completed = 0
    failed = 0
    start_time = time.time()

    logger.info(
        f"Starting {total_runs} runs with active thermal stabilization: "
        f"{len(configs)} configs × {len(datasets)} datasets × {len(seeds)} seeds on {device}"
    )

    results_summary = []

    # Initial cooldown before run 1
    active_thermal_cooldown(
        target_temp_c=target_temp_c,
        max_wait_s=max_cooldown_s,
        min_wait_s=min_cooldown_s,
        fixed_seconds=fixed_cooldown_s,
    )

    summary_path = Path(output_dir) / "experiments_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    def _save_summary():
        elapsed = time.time() - start_time
        with open(summary_path, "w") as f:
            json.dump({
                "total_runs": total_runs,
                "completed": len([r for r in results_summary if r.get("status", "").startswith("completed")]),
                "failed": failed,
                "elapsed_seconds": elapsed,
                "runs": results_summary,
            }, f, indent=2)

    for dataset in datasets:
        for seed in seeds:
            for config in configs:
                run_name = f"{config}_{dataset}_seed{seed}"
                completed += 1

                # Check if this run has already completed (allows resuming interrupted suites)
                run_file = Path(output_dir) / f"{run_name}.json"
                if run_file.exists():
                    try:
                        with open(run_file) as f:
                            cached_res = json.load(f)
                        if "final_accuracy" in cached_res and "energy" in cached_res:
                            acc = cached_res["final_accuracy"]
                            energy_wh = cached_res["energy"]["total_energy_kwh"] * 1000
                            logger.info(
                                f"\n{'='*60}\nRun {completed}/{total_runs}: {run_name} [CACHED]\n"
                                f"  Already completed with Acc: {acc*100:.2f}%, Energy: {energy_wh:.2f} Wh. Skipping...\n{'='*60}"
                            )
                            results_summary.append({
                                "run_name": run_name,
                                "config": config,
                                "dataset": dataset,
                                "seed": seed,
                                "final_accuracy": acc,
                                "best_accuracy": cached_res.get("best_accuracy", acc),
                                "total_energy_kwh": cached_res["energy"]["total_energy_kwh"],
                                "caapkwh": cached_res["energy"].get("caapkwh", 0),
                                "status": "completed (cached)",
                            })
                            _save_summary()
                            continue
                    except Exception as parse_err:
                        logger.warning(f"Corrupted cache file for {run_name}: {parse_err}. Re-running...")

                logger.info(f"\n{'='*60}\nRun {completed}/{total_runs}: {run_name}\n{'='*60}")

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
                        "best_accuracy": results.get("best_accuracy", results["final_accuracy"]),
                        "total_energy_kwh": results["energy"]["total_energy_kwh"],
                        "caapkwh": results["energy"].get("caapkwh", 0),
                        "status": "completed",
                    })
                    _save_summary()

                except Exception as e:
                    failed += 1
                    logger.error(f"✗ {run_name} FAILED: {e}")
                    import traceback
                    logger.error(traceback.format_exc())
                    results_summary.append({
                        "run_name": run_name,
                        "status": "failed",
                        "error": str(e),
                    })
                    _save_summary()
                    # Per user instruction: stop the run on error so the issue can be fixed
                    logger.error("Halting experiment suite on error as requested.")
                    raise e

                # Active thermal cooldown after EVERY run except the last one
                if completed < total_runs:
                    active_thermal_cooldown(
                        target_temp_c=target_temp_c,
                        max_wait_s=max_cooldown_s,
                        min_wait_s=min_cooldown_s,
                        fixed_seconds=fixed_cooldown_s,
                    )

    elapsed = time.time() - start_time
    _save_summary()

    if "raw_combined" in output_dir:
        analysis_out_dir = "./results_combined"
    elif "raw_new" in output_dir:
        analysis_out_dir = "./results_new"
    else:
        analysis_out_dir = "./results_cooldown"
    logger.info(
        f"Suite finished in {elapsed/60:.1f} minutes! Generating comparison tables and plots in {analysis_out_dir}..."
    )
    subprocess.run([
        sys.executable, "scripts/generate_results.py",
        "--input-dir", output_dir,
        "--output-dir", analysis_out_dir
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Thermal-Stabilized Experiment Suite")
    parser.add_argument("--configs", nargs="+", default=None, help="List of configs to run")
    parser.add_argument("--datasets", nargs="+", default=None, help="List of datasets to run (cifar10, mnist)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="List of seeds (e.g. 42 123 456)")
    parser.add_argument("--rounds", type=int, default=60, help="FL rounds per run")
    parser.add_argument("--target-temp", type=float, default=52.0, help="Target GPU cooldown temp in C")
    parser.add_argument("--max-wait", type=int, default=90, help="Max cooldown wait in seconds")
    parser.add_argument("--min-wait", type=int, default=20, help="Min cooldown wait in seconds")
    parser.add_argument("--fixed-cooldown", type=int, default=None, help="Fixed cooldown wait in seconds (overrides active)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=str, default="./results/raw_new")

    args = parser.parse_args()

    run_all_with_cooldown(
        configs=args.configs,
        datasets=args.datasets,
        seeds=args.seeds,
        num_rounds=args.rounds,
        device=args.device,
        output_dir=args.output_dir,
        target_temp_c=args.target_temp,
        max_cooldown_s=args.max_wait,
        min_cooldown_s=args.min_wait,
        fixed_cooldown_s=args.fixed_cooldown,
    )
