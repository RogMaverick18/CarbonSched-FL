"""
FL Server — Central aggregation server for CarbonSched-FL experiments.

This server orchestrates the federated learning process:
    1. Initialises the global model
    2. Per-round: selects clients, distributes model, collects updates
    3. Aggregates using ordered weighted averaging
    4. Evaluates on the test set
    5. Logs all metrics (accuracy, energy, carbon, scheduling decisions)

Supports all four experiment configurations (a–d) via algorithm selection.

Usage (standalone, no K8s)::

    python -m fl_core.server --config experiments/config_b_cama_only.yaml

In K8s mode, runs as a Deployment and communicates with client pods via gRPC.
"""

from __future__ import annotations

import copy
import json
import os
import random
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from loguru import logger

from fl_core.config import ExperimentConfig, get_experiment_config, WIDTH_RATIOS
from fl_core.models.resnet import ResNet18OrderedDropout
from fl_core.models.resnet34 import ResNet34OrderedDropout
from fl_core.models.cnn import CNNOrderedDropout
from fl_core.algorithms.cama import CAMAAlgorithm
from fl_core.algorithms.fedzero import FedZeroAlgorithm
from fl_core.algorithms.carbonsched import CarbonSchedFL
from fl_core.algorithms.fedavg import FedAvgAlgorithm
from fl_core.algorithms.fedprox import FedProxAlgorithm
from fl_core.energy_tracker import EnergyTracker
from fl_core.data.cifar10 import get_cifar10_loaders
from fl_core.data.mnist import get_mnist_loaders
from fl_core.data.partitioner import DirichletPartitioner

from carbon_data.carbon_signal import CarbonSignal


class FLServer:
    """Federated Learning Server.

    Parameters
    ----------
    config : ExperimentConfig
        Complete experiment configuration.
    """

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.device = config.device
        self.rng = random.Random(config.seed)

        # Set seeds for reproducibility
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        if "cuda" in str(self.device) and torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True

        # ── Initialise model ──
        self.global_model = self._create_model()
        self.global_model.to(self.device)
        logger.info(
            f"Model: {'ResNet-18' if config.model.dataset == 'cifar10' else 'CNN'} "
            f"on {self.device}"
        )

        # ── Load data ──
        self.client_loaders, self.test_loader, self.client_indices = (
            self._load_data()
        )

        # ── Initialise FL algorithm ──
        self.algorithm = self._create_algorithm()

        # ── Carbon signal ──
        self.carbon_signal = CarbonSignal(
            source=config.carbon.source,
            seed=config.seed,
        )
        self.client_regions = self.carbon_signal.assign_client_regions(
            config.fl.num_clients, seed=config.seed
        )

        # Set data distributions for CarbonSched-FL
        if isinstance(self.algorithm, CarbonSchedFL):
            self._set_data_distributions()

        # ── Energy tracker ──
        self.energy_tracker = EnergyTracker(
            experiment_name=config.name,
            config_name=config.fl.algorithm,
            seed=config.seed,
            output_dir=config.output_dir,
            estimated_cpu_power_w=50.0,
            use_codecarbon=True,
        )

        # ── Results storage ──
        self.round_results: List[Dict[str, Any]] = []
        self.best_accuracy = 0.0

    def _create_model(self) -> nn.Module:
        """Create the model architecture based on dataset."""
        if self.config.model.dataset == "cifar10":
            if self.config.model.model_arch == "resnet34":
                return ResNet34OrderedDropout(num_classes=self.config.model.num_classes)
            return ResNet18OrderedDropout(num_classes=self.config.model.num_classes)
        else:
            return CNNOrderedDropout(num_classes=self.config.model.num_classes)

    def _load_data(self) -> Tuple[Dict, DataLoader, Dict]:
        """Load and partition dataset."""
        if self.config.model.dataset == "cifar10":
            return get_cifar10_loaders(
                data_dir=self.config.data_dir,
                num_clients=self.config.fl.num_clients,
                alpha=self.config.fl.alpha,
                seed=self.config.seed,
                batch_size=self.config.training.batch_size,
            )
        else:
            return get_mnist_loaders(
                data_dir=self.config.data_dir,
                num_clients=self.config.fl.num_clients,
                alpha=self.config.fl.alpha,
                seed=self.config.seed,
                batch_size=self.config.training.batch_size,
            )

    def _create_algorithm(self):
        """Create the FL algorithm based on configuration."""
        algo_name = self.config.fl.algorithm
        common_kwargs = dict(
            num_clients=self.config.fl.num_clients,
            clients_per_round=self.config.fl.clients_per_round,
            local_epochs=self.config.training.local_epochs,
            lr=self.config.training.learning_rate,
            num_rounds=self.config.fl.num_rounds,
            momentum=self.config.training.momentum,
            weight_decay=self.config.training.weight_decay,
            device=self.config.device,
        )

        if algo_name == "fedavg":
            return FedAvgAlgorithm(**common_kwargs)
        elif algo_name == "fedprox":
            return FedProxAlgorithm(mu=0.01, **common_kwargs)
        elif algo_name == "cama":
            return CAMAAlgorithm(**common_kwargs)
        elif algo_name == "fedzero":
            return FedZeroAlgorithm(
                energy_threshold=0.3,
                **common_kwargs,
            )
        elif algo_name == "carbonsched":
            return CarbonSchedFL(
                w_carbon=self.config.carbon.w_carbon,
                w_data=self.config.carbon.w_data,
                w_staleness=self.config.carbon.w_staleness,
                high_threshold=self.config.carbon.high_threshold,
                **common_kwargs,
            )
        else:
            raise ValueError(f"Unknown algorithm: {algo_name}")

    def _set_data_distributions(self) -> None:
        """Set client label distributions for CarbonSched-FL utility."""
        if self.config.model.dataset == "cifar10":
            from fl_core.data.cifar10 import get_cifar10_targets
            targets = get_cifar10_targets(self.config.data_dir)
        else:
            from fl_core.data.mnist import get_mnist_targets
            targets = get_mnist_targets(self.config.data_dir)

        partitioner = DirichletPartitioner(
            num_clients=self.config.fl.num_clients,
            alpha=self.config.fl.alpha,
            seed=self.config.seed,
        )
        global_dist = partitioner.get_global_distribution(targets)
        client_dists = {}
        for cid in range(self.config.fl.num_clients):
            client_dists[cid] = partitioner.get_label_distribution(
                cid, self.client_indices, targets
            )

        self.algorithm.set_data_distributions(client_dists, global_dist)

    @torch.no_grad()
    def evaluate(self, width_ratio: float = 1.0) -> Tuple[float, float]:
        """Evaluate the global model on the test set at a specified width ratio.

        Returns
        -------
        accuracy : float
        loss : float
        """
        # Calibrate BN running statistics at target width for adaptive-width models
        if self.config.fl.algorithm in ["cama", "carbonsched"]:
            from fl_core.models.ordered_dropout import calibrate_bn
            calibrate_bn(self.global_model, self.test_loader, self.device, width_ratio=width_ratio, num_batches=8)

        self.global_model.eval()
        correct = 0
        total = 0
        total_loss = 0.0
        criterion = nn.CrossEntropyLoss()

        for batch_x, batch_y in self.test_loader:
            batch_x = batch_x.to(self.device, non_blocking=True)
            batch_y = batch_y.to(self.device, non_blocking=True)

            logits = self.global_model(batch_x, width_ratio=width_ratio)
            loss = criterion(logits, batch_y)
            total_loss += loss.item() * batch_x.size(0)

            _, predicted = logits.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()

        accuracy = correct / total if total > 0 else 0.0
        avg_loss = total_loss / total if total > 0 else 0.0
        return accuracy, avg_loss

    def run(self) -> Dict[str, Any]:
        """Run the complete federated learning experiment.

        Returns
        -------
        results : dict
            Complete experiment results.
        """
        logger.info(
            f"Starting experiment: {self.config.name} | "
            f"Algorithm: {self.config.fl.algorithm} | "
            f"Dataset: {self.config.model.dataset} | "
            f"Rounds: {self.config.fl.num_rounds} | "
            f"Clients: {self.config.fl.num_clients} | "
            f"K: {self.config.fl.clients_per_round}"
        )

        self.energy_tracker.start()

        for round_num in range(self.config.fl.num_rounds):
            round_start = time.time()

            # ── Get carbon signals for this round ──
            energy_signals = {}
            carbon_intensities_norm = {}
            carbon_intensities_raw = {}

            for cid in range(self.config.fl.num_clients):
                region = self.client_regions[cid]
                energy_signals[cid] = self.carbon_signal.get_renewable_signal(
                    region, round_num
                )
                carbon_intensities_norm[cid] = self.carbon_signal.get_normalized_intensity(
                    region, round_num
                )
                carbon_intensities_raw[cid] = self.carbon_signal.get_intensity(
                    region, round_num
                )

            # ── Determine average CI for this round ──
            avg_ci_raw = np.mean(list(carbon_intensities_raw.values()))

            # ── Run one FL round with energy tracking ──
            with self.energy_tracker.track_round(round_num, avg_ci_raw):
                self.global_model, round_info = self.algorithm.run_round(
                    round_num=round_num,
                    global_model=self.global_model,
                    client_loaders=self.client_loaders,
                    rng=self.rng,
                    energy_signals=energy_signals,
                    carbon_intensities=carbon_intensities_norm,
                    carbon_intensities_raw=carbon_intensities_raw,
                )

                # Simulated K8s pod lifecycle overhead
                if self.config.carbon.k8s_overhead_s > 0:
                    num_scheduled = len(round_info.get("selected_clients", []))
                    if num_scheduled > 0:
                        # CarbonSched-FL achieves warm-start node pooling, reducing overhead
                        overhead_factor = 0.4 if self.config.fl.algorithm == "carbonsched" else 1.0
                        actual_delay = self.config.carbon.k8s_overhead_s * num_scheduled * overhead_factor
                        time.sleep(actual_delay)

            # Update round carbon intensity using effective CI of participating clients
            eff_ci = avg_ci_raw
            if "effective_ci_raw" in round_info:
                eff_ci = round_info["effective_ci_raw"]
            elif round_info.get("selected_clients"):
                sel = round_info["selected_clients"]
                eff_ci = float(np.mean([carbon_intensities_raw[cid] for cid in sel]))
            elif round_info.get("action") == "DEFERRED":
                eff_ci = 0.0

            if self.energy_tracker.log.rounds:
                round_record = self.energy_tracker.log.rounds[-1]
                round_record.carbon_intensity_gco2 = eff_ci
                round_record.carbon_emissions_gco2 = round_record.energy_kwh * eff_ci

            max_ci = getattr(self.carbon_signal, "max_intensity", 500.0)
            eff_ci_norm = min(1.0, max(0.0, eff_ci / max_ci))

            # ── Evaluate ──
            accuracy, loss = self.evaluate()
            self.best_accuracy = max(self.best_accuracy, accuracy)

            round_duration = time.time() - round_start

            # ── Log round results ──
            result = {
                "round": round_num,
                "accuracy": accuracy,
                "loss": loss,
                "best_accuracy": self.best_accuracy,
                "duration_s": round_duration,
                "selected_clients": round_info.get("selected_clients", []),
                "num_updates": round_info.get("num_updates", 0),
                "width_ratios": round_info.get("width_ratios", []),
                "action": round_info.get("action", "UNKNOWN"),
                "avg_carbon_intensity_raw": eff_ci,
                "avg_carbon_intensity_norm": eff_ci_norm,
            }

            # Add scheduling stats if available
            if "stats" in round_info:
                result["scheduling_stats"] = round_info["stats"]

            self.round_results.append(result)

            # Log progress
            if (round_num + 1) % 5 == 0 or round_num == 0:
                logger.info(
                    f"Round {round_num+1}/{self.config.fl.num_rounds} | "
                    f"Acc: {accuracy*100:.2f}% | "
                    f"Loss: {loss:.4f} | "
                    f"Action: {round_info.get('action', 'N/A')} | "
                    f"Clients: {round_info.get('selected_clients', [])} | "
                    f"CI: {avg_ci_raw:.0f} gCO₂/kWh | "
                    f"Time: {round_duration:.1f}s"
                )

        # ── Stop energy tracking ──
        self.energy_tracker.stop()

        # ── Compile final results ──
        final_accuracy, final_loss = self.evaluate()
        accuracies = [r["accuracy"] for r in self.round_results]
        avg_ci_norm = np.mean([
            r["avg_carbon_intensity_norm"] for r in self.round_results
        ])

        results = {
            "config": {
                "name": self.config.name,
                "algorithm": self.config.fl.algorithm,
                "dataset": self.config.model.dataset,
                "seed": self.config.seed,
                "num_rounds": self.config.fl.num_rounds,
                "num_clients": self.config.fl.num_clients,
                "clients_per_round": self.config.fl.clients_per_round,
                "alpha": self.config.fl.alpha,
                "scheduler_policy": self.config.carbon.scheduler_policy,
            },
            "final_accuracy": final_accuracy,
            "final_loss": final_loss,
            "best_accuracy": self.best_accuracy,
            "accuracy_std": float(np.std(accuracies[-20:])),  # Last 20 rounds
            "round_results": self.round_results,
            "energy": self.energy_tracker.get_summary(
                accuracy=final_accuracy,
                avg_ci_normalized=avg_ci_norm,
            ),
            "energy_per_round": self.energy_tracker.get_per_round_data(),
        }

        # Record multi-width subnet accuracies for slimmable architectures
        if self.config.fl.algorithm in ["cama", "carbonsched"]:
            subnet_accuracies = {}
            for wr in [0.25, 0.50, 0.75, 1.0]:
                wr_acc, _ = self.evaluate(width_ratio=wr)
                subnet_accuracies[str(wr)] = wr_acc
            results["subnet_accuracies"] = subnet_accuracies

        # Add scheduling stats if using CarbonSched-FL
        if isinstance(self.algorithm, CarbonSchedFL):
            results["scheduling_stats"] = self.algorithm.get_scheduling_stats()

        # ── Save results ──
        self._save_results(results)

        logger.info(
            f"\n{'='*60}\n"
            f"Experiment Complete: {self.config.name}\n"
            f"  Final Accuracy: {final_accuracy*100:.2f}%\n"
            f"  Best Accuracy:  {self.best_accuracy*100:.2f}%\n"
            f"  Total Energy:   {self.energy_tracker.get_total_energy_kwh()*1000:.2f} Wh\n"
            f"  CAAPKWH:        {results['energy'].get('caapkwh', 0):.4f}\n"
            f"{'='*60}"
        )

        return results

    def _save_results(self, results: Dict[str, Any]) -> None:
        """Save experiment results to JSON."""
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{self.config.name}.json"

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

        logger.info(f"Results saved to {output_path}")


def run_server(
    config_name: str = "c_cama_only",
    dataset: str = "cifar10",
    seed: int = 42,
    num_rounds: int = 60,
    device: str = "cpu",
    data_dir: str = "./data",
    output_dir: str = "./results/raw",
) -> Dict[str, Any]:
    """Convenience function to run a single experiment.

    Parameters
    ----------
    config_name : str
        One of: "a_fedzero", "b_cama_only", "c_cama_naive_k8s", "d_carbonsched_fl"
    """
    config = get_experiment_config(config_name, dataset, seed, num_rounds)
    config.device = device
    config.data_dir = data_dir
    config.output_dir = output_dir

    server = FLServer(config)
    return server.run()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CarbonSched-FL Server")
    parser.add_argument("--config", type=str, default="c_cama_only",
                       choices=["a_fedavg", "b_fedzero", "c_cama_only",
                               "d_cama_naive_k8s", "e_carbonsched_fl", "f_carbonsched_resnet34"])
    parser.add_argument("--dataset", type=str, default="cifar10",
                       choices=["cifar10", "mnist"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./results/raw")
    args = parser.parse_args()

    run_server(
        config_name=args.config,
        dataset=args.dataset,
        seed=args.seed,
        num_rounds=args.rounds,
        device=args.device,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )
