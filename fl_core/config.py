"""
Global configuration and hyperparameters for CarbonSched-FL experiments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    # CIFAR-10 → ResNet-18 (or ResNet-34 for ablation), MNIST → CNN
    dataset: str = "cifar10"
    num_classes: int = 10
    model_arch: str = "resnet18"          # "resnet18" | "resnet34"
    base_channels: List[int] = field(
        default_factory=lambda: [64, 128, 256, 512]
    )


@dataclass
class TrainingConfig:
    """Per-client training configuration."""
    local_epochs: int = 2
    learning_rate: float = 0.01
    lr_scheduler: str = "cosine"          # "cosine" | "step" | "none"
    momentum: float = 0.9
    weight_decay: float = 1e-4
    batch_size: int = 64
    optimizer: str = "sgd"                # "sgd" | "adam"


@dataclass
class FLConfig:
    """Federated Learning configuration."""
    num_clients: int = 10
    clients_per_round: int = 1            # 10% participation (1 of 10) matching baseline runs & METHODOLOGY.md
    num_rounds: int = 60
    alpha: float = 0.5                    # Dirichlet concentration
    algorithm: str = "carbonsched"        # "fedavg" | "fedprox" | "cama" | "fedzero" | "carbonsched"


@dataclass
class CarbonConfig:
    """Carbon-aware scheduling configuration."""
    source: str = "api"                   # "api" | "synthetic"
    high_threshold: float = 400.0         # gCO₂/kWh — defer if all regions above
    low_threshold: float = 200.0          # gCO₂/kWh — full scheduling below this
    scheduler_policy: str = "none"        # "none" | "naive" | "carbon_aware"
    # CarbonSched-FL utility weights
    w_carbon: float = 0.35
    w_data: float = 0.25
    w_staleness: float = 0.40
    # Simulated K8s pod lifecycle overhead (seconds per client per round)
    k8s_overhead_s: float = 0.0


@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""
    name: str = "experiment"
    seed: int = 42
    device: str = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    data_dir: str = "./data"
    output_dir: str = "./results/raw"
    deterministic: bool = True

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    fl: FLConfig = field(default_factory=FLConfig)
    carbon: CarbonConfig = field(default_factory=CarbonConfig)


# ── Width ratios (CAMA's 4 model-size levels) ───────────────────────────
WIDTH_RATIOS: List[float] = [0.25, 0.50, 0.75, 1.0]

# ── Random seeds for multi-seed experiments (3-5 seeds) ─────────────────
EXPERIMENT_SEEDS: List[int] = [42, 123, 456, 789, 1024]

# ── CIFAR-10 accuracy targets for time-to-target metric ─────────────────
CIFAR10_TARGET_ACCURACY: float = 0.60   # 60%
MNIST_TARGET_ACCURACY: float = 0.90     # 90%


def get_experiment_config(
    config_name: str,
    dataset: str = "cifar10",
    seed: int = 42,
    num_rounds: int = 60,
) -> ExperimentConfig:
    """Factory for the experimental configurations.

    Parameters
    ----------
    config_name : str
        One of "a_fedavg", "a_fedprox", "b_fedzero", "c_cama_only",
        "d_cama_naive_k8s", "e_carbonsched_fl", "e_carbonsched_algo".
    dataset : str
        "cifar10" or "mnist"
    seed : int
        Random seed for this run.
    num_rounds : int
        Number of FL rounds.
    """
    num_classes = 10
    cfg = ExperimentConfig(
        name=f"{config_name}_{dataset}_seed{seed}",
        seed=seed,
        model=ModelConfig(dataset=dataset, num_classes=num_classes),
        training=TrainingConfig(),
        fl=FLConfig(num_rounds=num_rounds),
        carbon=CarbonConfig(),
    )

    if config_name == "a_fedavg":
        cfg.fl.algorithm = "fedavg"
        cfg.carbon.scheduler_policy = "none"

    elif config_name == "a_fedprox":
        cfg.fl.algorithm = "fedprox"
        cfg.carbon.scheduler_policy = "none"

    elif config_name == "b_fedzero":
        cfg.fl.algorithm = "fedzero"
        cfg.carbon.scheduler_policy = "none"

    elif config_name == "c_cama_only":
        cfg.fl.algorithm = "cama"
        cfg.carbon.scheduler_policy = "none"

    elif config_name == "d_cama_naive_k8s":
        cfg.fl.algorithm = "cama"
        cfg.carbon.scheduler_policy = "naive"
        cfg.carbon.k8s_overhead_s = 3.0   # Simulated pod lifecycle overhead

    elif config_name == "e_carbonsched_fl":
        cfg.fl.algorithm = "carbonsched"
        cfg.carbon.scheduler_policy = "carbon_aware"
        cfg.carbon.k8s_overhead_s = 3.0   # Same base K8s overhead as (d)

    elif config_name == "e_carbonsched_algo":
        cfg.fl.algorithm = "carbonsched"
        cfg.carbon.scheduler_policy = "carbon_aware"
        cfg.carbon.k8s_overhead_s = 0.0   # Standalone algorithmic baseline (no K8s overhead)

    elif config_name == "f_carbonsched_resnet34":
        cfg.fl.algorithm = "carbonsched"
        cfg.carbon.scheduler_policy = "carbon_aware"
        cfg.carbon.k8s_overhead_s = 3.0
        cfg.model.model_arch = "resnet34"  # Ablation: larger model

    else:
        raise ValueError(f"Unknown config: {config_name}")

    return cfg
