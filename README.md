# CarbonSched-FL: Carbon-Aware Kubernetes-Orchestrated Federated Learning

**Extending CAMA's adaptive model-sizing with real Kubernetes container orchestration and a novel carbon-aware client selection + scheduling policy.**

## Problem Statement

CAMA (2025) and all existing green-FL works evaluate carbon-awareness only at the algorithmic/simulation level. None test under real container-orchestration conditions where client nodes are Kubernetes pods dynamically scheduled based on regional carbon intensity. **CarbonSched-FL** bridges this gap.

## Novel Contributions

1. **CarbonSched-FL Algorithm**: Multi-signal client selection utility combining carbon intensity, data utility (JS-divergence), and training staleness — implemented as K8s-native scheduling decisions
2. **Temporal Shifting**: Defer entire FL rounds during high-carbon windows via K8s admission webhook
3. **Spatial Shifting**: Relocate client pods to low-carbon K8s nodes in real-time
4. **CAAPKWH Metric**: Carbon-Adjusted Accuracy Per kWh — rewards high accuracy, low energy, and training during clean grid windows

## Architecture

```
┌─────────────────────────────────────────────────┐
│                  K8s Cluster (KinD)               │
│                                                   │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐       │
│  │ Worker 1 │  │ Worker 2 │  │ Worker 3 │       │
│  │ (Solar)  │  │ (Wind)   │  │ (Mixed)  │       │
│  │ Low CI   │  │ Low CI   │  │ Med CI   │       │
│  └──────────┘  └──────────┘  └──────────┘       │
│       ↑              ↑              ↑             │
│       └──────────────┼──────────────┘             │
│                      │                             │
│  ┌───────────────────┴───────────────────────┐   │
│  │     Carbon-Aware Admission Webhook        │   │
│  │  (Mutating: nodeSelector injection,       │   │
│  │   pod deferral, carbon annotations)       │   │
│  └───────────────────┬───────────────────────┘   │
│                      │                             │
│  ┌───────────────────┴───────────────────────┐   │
│  │              FL Server Pod                 │   │
│  │  (Model aggregation, client selection,     │   │
│  │   energy tracking, experiment logging)     │   │
│  └────────────────────────────────────────────┘   │
│                                                   │
│  ┌────────┐ ┌────────┐ ... ┌────────┐           │
│  │Client 0│ │Client 1│     │Client 9│           │
│  │  Pod   │ │  Pod   │     │  Pod   │           │
│  └────────┘ └────────┘     └────────┘           │
└─────────────────────────────────────────────────┘
         ↕
┌─────────────────┐    ┌──────────────────┐
│ UK Carbon API   │    │ CodeCarbon       │
│ (Real-time CI)  │    │ (Energy Tracking)│
└─────────────────┘    └──────────────────┘
```

## Quick Start

### 1. Prerequisites
- Python 3.10+
- Docker Desktop
- NVIDIA GPU with CUDA 12.1+
- `kind` CLI installed

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run a Single Experiment (Standalone, No K8s)
```bash
# CAMA baseline on CIFAR-10
python -m experiments.run_experiment --config b_cama_only --dataset cifar10 --seed 42 --rounds 100

# CarbonSched-FL (our method) on MNIST
python -m experiments.run_experiment --config d_carbonsched_fl --dataset mnist --seed 42 --rounds 100
```

### 4. Run All Experiments (40 runs)
```bash
python -m experiments.run_all_experiments --rounds 100 --device cuda
```

### 5. Generate Results
```bash
python scripts/generate_results.py --input-dir results/raw --output-dir results
```

### 6. K8s Deployment (Optional)
```bash
bash scripts/setup_kind_cluster.sh
bash scripts/build_images.sh
bash scripts/deploy_to_k8s.sh
```

## Experimental Configurations

| Config | Algorithm | Client Selection | K8s Scheduling | Width Adaptation |
|--------|-----------|-----------------|---------------|------------------|
| **(a)** | FedZero | Energy-gate | None | Fixed (1.0) |
| **(b)** | CAMA | Random (1/10) | None | Energy-based |
| **(c)** | CAMA | Random (1/10) | Naive round-robin | Energy-based |
| **(d)** | CarbonSched-FL | Utility-based (1/10) | Carbon-aware webhook | Energy-based |

## Project Structure

```
Delcon/
├── fl_core/          # Core FL: models, algorithms, data, server/client
├── carbon_data/      # Carbon intensity: UK API, synthetic fallback
├── scheduler/        # K8s carbon-aware admission webhook
├── docker/           # Dockerfiles for FL and scheduler images
├── k8s_manifests/    # KinD cluster config + deployment YAMLs
├── experiments/      # Experiment configs (a-d) + runners
├── results/          # Auto-generated comparison table + plots
└── scripts/          # Utility scripts (cluster, build, deploy)
```

## Citation

```bibtex
@article{carbonsched2025,
  title={CarbonSched-FL: Carbon-Aware Kubernetes-Orchestrated Federated Learning},
  year={2025},
}
```

## References

- **CAMA**: "Energy-efficient Federated Learning with Dynamic Model Size Allocation" (arXiv 2024, denoslab/CAMA)
- **FedZero**: "Towards Zero-Carbon Federated Learning via Renewable Excess Energy" (BIFOLD, 2024)
- **HeteroFL**: "HeteroFL: Computation and Communication Efficient Federated Learning for Heterogeneous Clients" (ICLR 2021)
- **EcoLearn**: Carbon-aware FL with over-provisioning and straggler mitigation (2025)
- **UK Carbon Intensity API**: https://carbonintensity.org.uk/
