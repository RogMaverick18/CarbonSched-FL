"""
Generate Publication-Ready Convergence Plots for CIFAR-10 and MNIST.
Optimized for Springer CCIS / LNCS Single-Column Layout:
- Large, high-contrast, bold sans-serif typography readable at column scale (8-12 pt equivalent)
- Uncompressed vertical canvas (aspect ratio ~1.52:1 instead of 1.90:1) with plenty of breathing room
- Clean, concise 2-column legend in lower right (no cluttered text or numbers)
- Dashed curves for Default BatchNorm on BOTH CIFAR-10 and MNIST
- Consistent color palette and line hierarchy across both datasets
- 300 DPI high resolution
"""

import json
import glob
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

def load_curves(pattern):
    files = sorted(glob.glob(pattern))
    curves = []
    for f in files:
        data = json.load(open(f))
        curves.append([r["accuracy"] * 100 for r in data.get("round_results", [])])
    if not curves:
        return None, None, None
    arr = np.array(curves)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    rounds = np.arange(1, len(mean) + 1)
    return rounds, mean, std

def generate_cifar10_plot(output_paths):
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=300)
    
    configs = [
        ("results/raw_combined/e_carbonsched_algo_cifar10_seed*.json", "CarbonSched (Algo)", "#16a085", "-", 2.4, 0.16),
        ("results/raw_combined/e_carbonsched_fl_cifar10_seed*.json", "CarbonSched-FL (K8s)", "#27ae60", "-", 2.6, 0.18),
        ("results/raw_combined/c_cama_only_cifar10_seed*.json", "CAMA (Switchable BN)", "#2980b9", "-", 2.0, 0.14),
        ("results/raw_combined/b_fedzero_cifar10_seed*.json", "FedZero", "#c0392b", "-", 1.9, 0.12),
        ("results/raw_combined/a_fedavg_cifar10_seed*.json", "FedAvg (Baseline)", "#7f8c8d", "-", 1.9, 0.12),
        ("results/raw_combined/d_cama_naive_k8s_cifar10_seed*.json", "CAMA + Naive K8s", "#f39c12", "-", 1.9, 0.12),
        ("results/raw_cooldown/c_cama_only_cifar10_seed*.json", "CAMA (Default BN)", "#d35400", "--", 2.0, 0.10),
    ]
    
    for pattern, label, color, ls, lw, alpha in configs:
        rounds, mean, std = load_curves(pattern)
        if mean is None:
            continue
        ax.plot(rounds, mean, label=label, color=color, linestyle=ls, linewidth=lw)
        ax.fill_between(rounds, np.maximum(0, mean - std), np.minimum(100, mean + std), alpha=alpha, color=color)

    ax.set_xlabel("Communication Round ($T$)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Top-1 Test Accuracy (%)", fontsize=11.5, fontweight="bold")
    ax.set_title("CIFAR-10 Test Accuracy Convergence", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlim(1, 60)
    ax.set_ylim(20, 82)
    ax.tick_params(axis="both", which="major", labelsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.45)
    
    # Clean 2-column legend in lower right
    ax.legend(loc="lower right", fontsize=8.8, framealpha=0.95, edgecolor="#bdc3c7", ncol=2)
    
    fig.tight_layout()
    for p in output_paths:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300)
        print(f"Saved: {p}")
    plt.close(fig)

def generate_mnist_plot(output_paths):
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=300)
    
    configs = [
        ("results/raw_combined/e_carbonsched_algo_mnist_seed*.json", "CarbonSched (Algo)", "#16a085", "-", 2.4, 0.16),
        ("results/raw_combined/e_carbonsched_fl_mnist_seed*.json", "CarbonSched-FL (K8s)", "#27ae60", "-", 2.6, 0.18),
        ("results/raw_combined/b_fedzero_mnist_seed*.json", "FedZero", "#c0392b", "-", 1.9, 0.12),
        ("results/raw_combined/a_fedavg_mnist_seed*.json", "FedAvg (Baseline)", "#7f8c8d", "-", 1.9, 0.12),
        ("results/raw_combined/d_cama_naive_k8s_mnist_seed*.json", "CAMA + Naive K8s", "#f39c12", "-", 1.9, 0.12),
        ("results/raw_combined/c_cama_only_mnist_seed*.json", "CAMA (Switchable BN)", "#2980b9", "-", 2.0, 0.14),
        ("results/raw_cooldown/c_cama_only_mnist_seed*.json", "CAMA (Default BN)", "#d35400", "--", 2.0, 0.10),
    ]
    
    for pattern, label, color, ls, lw, alpha in configs:
        rounds, mean, std = load_curves(pattern)
        if mean is None:
            continue
        ax.plot(rounds, mean, label=label, color=color, linestyle=ls, linewidth=lw)
        ax.fill_between(rounds, np.maximum(0, mean - std), np.minimum(100, mean + std), alpha=alpha, color=color)

    ax.set_xlabel("Communication Round ($T$)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Top-1 Test Accuracy (%)", fontsize=11.5, fontweight="bold")
    ax.set_title("MNIST Test Accuracy Convergence", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlim(1, 60)
    ax.set_ylim(88, 100)
    ax.tick_params(axis="both", which="major", labelsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.45)
    
    ax.legend(loc="lower right", fontsize=8.8, framealpha=0.95, edgecolor="#bdc3c7", ncol=2)
    
    fig.tight_layout()
    for p in output_paths:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300)
        print(f"Saved: {p}")
    plt.close(fig)

if __name__ == "__main__":
    cifar_outputs = [
        "results_combined/plots/accuracy_convergence_cifar10.png",
        "paper/figures/accuracy_convergence_cifar10.png"
    ]
    mnist_outputs = [
        "results_combined/plots/accuracy_convergence_mnist.png",
        "paper/figures/accuracy_convergence_mnist.png"
    ]
    
    print("Generating clean, publication-ready CIFAR-10 plot...")
    generate_cifar10_plot(cifar_outputs)
    
    print("Generating clean, publication-ready MNIST plot...")
    generate_mnist_plot(mnist_outputs)
    print("All convergence plots generated successfully!")
