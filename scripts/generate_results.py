"""
Results Generator — Create comparison table, plots, and statistical tests.

Reads per-experiment JSON logs from ``results/raw/`` and generates:
    1. comparison_table.csv — full results comparison
    2. accuracy_convergence.png — convergence curves
    3. energy_comparison.png — per-config energy bar chart
    4. caapkwh_comparison.png — CAAPKWH bar chart with p-values
    5. statistical_tests.txt — paired t-test and Wilcoxon results

Usage::

    python scripts/generate_results.py --input-dir results/raw --output-dir results
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from loguru import logger

try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False
    logger.warning("matplotlib/seaborn not available — skipping plots")


CONFIG_LABELS = {
    "a_fedavg": "(a) FedAvg (Baseline)",
    "a_fedprox": "(a_prox) FedProx",
    "b_fedzero": "(b) FedZero",
    "c_cama_only": "(c) CAMA Only",
    "d_cama_naive_k8s": "(d) CAMA+Naive K8s",
    "e_carbonsched_algo": "(e_algo) CarbonSched (No K8s)",
    "e_carbonsched_fl": "(e) CarbonSched-FL",
    "f_carbonsched_resnet34": "(f) CarbonSched (ResNet-34)",
}

CONFIG_ORDER = [
    "a_fedavg", "a_fedprox", "b_fedzero", "c_cama_only",
    "d_cama_naive_k8s", "e_carbonsched_algo", "e_carbonsched_fl", "f_carbonsched_resnet34"
]


def load_results(input_dir: str) -> Dict[str, List[Dict]]:
    """Load all experiment result JSON files.

    Returns
    -------
    results : Dict[str, List[Dict]]
        Mapping config_name → list of result dicts (one per seed).
    """
    results: Dict[str, List[Dict]] = {}
    input_path = Path(input_dir)

    if not input_path.exists():
        logger.error(f"Input directory not found: {input_path}")
        return {}

    for json_file in sorted(input_path.glob("*.json")):
        if json_file.name == "experiments_summary.json":
            continue
        try:
            with open(json_file) as f:
                data = json.load(f)

            # Map back to config key robustly
            name = data.get("config", {}).get("name", "")
            key = "unknown"
            for k in CONFIG_ORDER:
                if name.startswith(k):
                    key = k
                    break

            if key == "unknown":
                logger.warning(f"Could not map config name: {name}")
                continue

            if key not in results:
                results[key] = []
            results[key].append(data)

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Skipping {json_file}: {e}")

    return results


def generate_comparison_table(
    results: Dict[str, List[Dict]],
    output_dir: str,
) -> pd.DataFrame:
    """Generate comparison table CSVs separated cleanly by dataset."""
    all_datasets = set()
    for runs in results.values():
        for r in runs:
            all_datasets.add(r.get("config", {}).get("dataset", "unknown"))

    all_rows = []
    for dataset in sorted(all_datasets):
        rows = []
        for config_key in CONFIG_ORDER:
            if config_key not in results:
                continue

            runs = [r for r in results[config_key] if r.get("config", {}).get("dataset") == dataset]
            if not runs:
                continue

            label = CONFIG_LABELS.get(config_key, config_key)
            accuracies = [r["final_accuracy"] for r in runs]
            energies = [r["energy"]["total_energy_kwh"] for r in runs]
            caapkwhs = [r["energy"].get("caapkwh", 0) for r in runs]
            carbons = [r["energy"].get("total_carbon_gco2", 0) for r in runs]

            row = {
                "Dataset": dataset,
                "Config": label,
                "Final Acc (%)": f"{np.mean(accuracies)*100:.2f} ± {np.std(accuracies)*100:.2f}",
                "Best Acc (%)": f"{np.mean([r['best_accuracy'] for r in runs])*100:.2f}",
                "Acc Std (last 20)": f"{np.mean([r.get('accuracy_std', 0) for r in runs])*100:.2f}",
                "Energy (kWh)": f"{np.mean(energies):.4f} ± {np.std(energies):.4f}",
                "Carbon (gCO2)": f"{np.mean(carbons):.1f} ± {np.std(carbons):.1f}",
                "CAAPKWH": f"{np.mean(caapkwhs):.4f} ± {np.std(caapkwhs):.4f}",
                "Num Runs": len(runs),
            }

            if config_key in ["e_carbonsched_fl", "e_carbonsched_algo", "f_carbonsched_resnet34"]:
                sched_stats = [r.get("scheduling_stats", {}) for r in runs]
                deferrals = [s.get("deferrals", 0) for s in sched_stats]
                relocations = [s.get("relocations", 0) for s in sched_stats]
                row["Deferrals"] = f"{np.mean(deferrals):.1f}"
                row["Relocations"] = f"{np.mean(relocations):.1f}"

            rows.append(row)
            all_rows.append(row)

        df_ds = pd.DataFrame(rows)
        ds_path = Path(output_dir) / f"comparison_table_{dataset}.csv"
        ds_path.parent.mkdir(parents=True, exist_ok=True)
        df_ds.to_csv(ds_path, index=False)
        logger.info(f"Comparison table for {dataset} saved to {ds_path}")

    # Also save unified summary table with Dataset column
    df_all = pd.DataFrame(all_rows)
    csv_path = Path(output_dir) / "comparison_table.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(csv_path, index=False)
    logger.info(f"Summary comparison table saved to {csv_path}")

    return df_all


def _cohens_d(x, y):
    """Calculate Cohen's d for paired samples."""
    diff = np.array(x) - np.array(y)
    return np.mean(diff) / (np.std(diff, ddof=1) + 1e-8)


def _run_comparison(
    results: Dict[str, List[Dict]],
    key1: str,
    key2: str,
    desc: str
) -> str:
    if key1 not in results or key2 not in results:
        return f"Skipping {desc} — missing data\n"

    r1 = results[key1]
    r2 = results[key2]

    datasets = set([r.get("config", {}).get("dataset", "unknown") for r in r1 + r2])
    out = f"--- {desc} ({key1} vs {key2}) ---\n"

    for dataset in sorted(datasets):
        r1_ds = [r for r in r1 if r.get("config", {}).get("dataset", "unknown") == dataset]
        r2_ds = [r for r in r2 if r.get("config", {}).get("dataset", "unknown") == dataset]

        # Match by seed
        r1_by_seed = {r["config"]["seed"]: r for r in r1_ds}
        r2_by_seed = {r["config"]["seed"]: r for r in r2_ds}
        common_seeds = sorted(set(r1_by_seed.keys()) & set(r2_by_seed.keys()))

        if len(common_seeds) < 2:
            out += f"  [{dataset}] Skipping — need >=2 common seeds\n\n"
            continue

        metrics = [
            ("Accuracy", lambda r: r["final_accuracy"]),
            ("Energy (kWh)", lambda r: r["energy"]["total_energy_kwh"]),
            ("CAAPKWH", lambda r: r["energy"].get("caapkwh", 0))
        ]

        out += f"  Dataset: {dataset} (Paired seeds: {common_seeds})\n"

        for m_name, extractor in metrics:
            v1 = [extractor(r1_by_seed[s]) for s in common_seeds]
            v2 = [extractor(r2_by_seed[s]) for s in common_seeds]
            
            t_stat, p_t = stats.ttest_rel(v1, v2)
            try:
                w_stat, p_w = stats.wilcoxon(v1, v2)
            except ValueError:
                w_stat, p_w = 0, 1.0 # Handle zero diffs
                
            d = _cohens_d(v1, v2)

            out += (
                f"    {m_name}:\n"
                f"      {key1}: mean={np.mean(v1):.4f}, {key2}: mean={np.mean(v2):.4f}\n"
                f"      t-test: p={p_t:.4f} {'*' if p_t<0.05 else ''}\n"
                f"      Wilcoxon: p={p_w:.4f} {'*' if p_w<0.05 else ''}\n"
                f"      Cohen's d: {d:.2f}\n"
            )
        out += "\n"
    return out


def run_statistical_tests(
    results: Dict[str, List[Dict]],
    output_dir: str,
) -> None:
    """Run comprehensive statistical tests."""
    report = "Statistical Analysis Report\n===========================\n\n"

    comparisons = [
        ("a_fedavg", "a_fedprox", "FedAvg vs FedProx (Proximal Regularization)"),
        ("a_fedavg", "c_cama_only", "CAMA Width Adaptation Benefit"),
        ("a_fedavg", "e_carbonsched_algo", "FedAvg vs CarbonSched (Algorithmic)"),
        ("b_fedzero", "e_carbonsched_algo", "FedZero vs CarbonSched (Algorithmic)"),
        ("c_cama_only", "d_cama_naive_k8s", "K8s Orchestration Overhead"),
        ("d_cama_naive_k8s", "e_carbonsched_fl", "Carbon-Aware Scheduling Benefit"),
        ("c_cama_only", "e_carbonsched_fl", "End-to-End CAMA vs CarbonSched"),
    ]

    for k1, k2, desc in comparisons:
        report += _run_comparison(results, k1, k2, desc)

    print(report)

    test_path = Path(output_dir) / "statistical_tests.txt"
    test_path.parent.mkdir(parents=True, exist_ok=True)
    with open(test_path, "w") as f:
        f.write(report)
    logger.info(f"Statistical tests saved to {test_path}")


def generate_plots(
    results: Dict[str, List[Dict]],
    output_dir: str,
) -> None:
    """Generate all result plots."""
    if not HAS_PLOTTING:
        return

    plot_dir = Path(output_dir) / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", palette="deep")
    colors = {
        "a_fedavg": "#95a5a6",
        "a_fedprox": "#8e44ad",
        "b_fedzero": "#e74c3c", 
        "c_cama_only": "#3498db",
        "d_cama_naive_k8s": "#f39c12",
        "e_carbonsched_algo": "#1abc9c",
        "e_carbonsched_fl": "#2ecc71",
        "f_carbonsched_resnet34": "#9b59b6"
    }

    # Split by dataset for convergence curves
    datasets = set()
    for runs in results.values():
        for r in runs:
            datasets.add(r["config"].get("dataset", "unknown"))

    for ds in datasets:
        fig, ax = plt.subplots(1, 1, figsize=(12, 7))
        for config_key in CONFIG_ORDER:
            if config_key not in results:
                continue
            
            runs = [r for r in results[config_key] if r["config"].get("dataset") == ds]
            if not runs:
                continue
                
            label = CONFIG_LABELS.get(config_key, config_key)

            all_curves = []
            for run in runs:
                curve = [r["accuracy"] for r in run.get("round_results", [])]
                if curve:
                    all_curves.append(curve)

            if not all_curves:
                continue

            max_len = max(len(c) for c in all_curves)
            padded = [c + [c[-1]] * (max_len - len(c)) for c in all_curves]
            arr = np.array(padded)
            mean = arr.mean(axis=0) * 100
            std = arr.std(axis=0) * 100
            rounds = np.arange(len(mean))

            color = colors.get(config_key, "#888888")
            ax.plot(rounds, mean, label=label, color=color, linewidth=2)
            ax.fill_between(rounds, mean - std, mean + std, alpha=0.2, color=color)

        ax.set_xlabel("Round", fontsize=14)
        ax.set_ylabel("Test Accuracy (%)", fontsize=14)
        ax.set_title(f"Accuracy Convergence — {ds.upper()}", fontsize=16)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(plot_dir / f"accuracy_convergence_{ds}.png", dpi=150)
        plt.close(fig)
        logger.info(f"Plot saved: accuracy_convergence_{ds}.png")

    # Metrics Bar Charts
    for metric_name, metric_label, filename, extractor in [
        ("Total Energy (Wh)", "Total Energy (Wh) (lower is better)", "energy_comparison.png", lambda r: r["energy"]["total_energy_kwh"] * 1000),
        ("CAAPKWH", "CAAPKWH (higher is better)", "caapkwh_comparison.png", lambda r: r["energy"].get("caapkwh", 0))
    ]:
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        labels_list = []
        means = []
        stds = []
        bar_colors = []

        for config_key in CONFIG_ORDER:
            if config_key not in results:
                continue
            runs = results[config_key]
            vals = [extractor(r) for r in runs]
            labels_list.append(CONFIG_LABELS.get(config_key, config_key))
            means.append(np.mean(vals))
            stds.append(np.std(vals))
            bar_colors.append(colors.get(config_key, "#888888"))

        x = np.arange(len(labels_list))
        bars = ax.bar(x, means, yerr=stds, capsize=5, color=bar_colors, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels_list, fontsize=10, rotation=15, ha="right")
        ax.set_ylabel(metric_label, fontsize=14)
        ax.set_title(f"{metric_name} Comparison", fontsize=16)
        ax.grid(True, alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(plot_dir / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Plot saved: {filename}")


def main():
    parser = argparse.ArgumentParser(description="Generate results table and plots")
    parser.add_argument("--input-dir", type=str, default="./results/raw")
    parser.add_argument("--output-dir", type=str, default="./results")
    args = parser.parse_args()

    results = load_results(args.input_dir)
    if not results:
        logger.error("No results found. Run experiments first.")
        return

    logger.info(f"Loaded results: {', '.join(f'{k}: {len(v)} runs' for k, v in results.items())}")

    # Generate outputs
    df = generate_comparison_table(results, args.output_dir)
    print("\n" + df.to_string(index=False) + "\n")

    run_statistical_tests(results, args.output_dir)
    generate_plots(results, args.output_dir)


if __name__ == "__main__":
    main()
