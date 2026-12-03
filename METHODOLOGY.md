# Methodology and Scaling Decisions

This document transparently records all deliberate design decisions made to adapt the CarbonSched-FL research setup to local hardware constraints.

## 1. Client Scaling: 100 → 10

| Parameter | CAMA Paper | CarbonSched-FL | Justification |
|-----------|-----------|---------------|---------------|
| Total clients | 100 | 10 | Local KinD cluster resource constraints |
| Selected per round | 10 (10%) | 1 (10%) | **Preserves partial participation ratio** |
| Dirichlet α | 0.5 | 0.5 | Identical non-IID heterogeneity |

### Why 1 client per round, not 5

Selecting 5 of 10 (50% participation) is fundamentally different from CAMA's 10 of 100 (10%). In FL research, partial participation is a central challenge — the server never sees most clients in any given round. At 50%, this challenge nearly vanishes.

We select 1–2 of 10 clients per round (10–20%), preserving the partial participation dynamic that is central to real FL deployments.

### Implications

- Fewer clients means each client's non-IID shard is larger → slightly less severe heterogeneity per client, but the Dirichlet concentration α=0.5 still produces meaningful class imbalance
- Smaller client pools are more sensitive to which specific clients get selected → we run 5 random seeds and report mean ± std

This is a known and documented practice in reproducibility-focused FL research on constrained hardware (Wang et al., 2023; McMahan et al., 2017 use similar scaling in ablations).

## 2. Training Rounds: 500+ → 100

| Parameter | CAMA Paper | CarbonSched-FL | Justification |
|-----------|-----------|---------------|---------------|
| Total rounds | 500+ | 100 | Sufficient for convergence at smaller scale |

### Convergence verification

- We plot accuracy/loss curves for all 4 configs across all 100 rounds
- If curves plateau before round 100, we cite the plateau round as evidence
- If curves are still rising at round 100, we note this in limitations

### Reframing the primary claim

We do NOT claim to beat CAMA's absolute accuracy numbers (69.58% CIFAR-10, 93.44% MNIST) from their 100-client, 500-round setup. Instead:

**Our primary claim**: Under identical constrained conditions (10 clients, 100 rounds), config (d) CarbonSched-FL shows statistically significant improvement over config (b) CAMA-alone on the carbon-adjusted efficiency metric (CAAPKWH).

**Internal validity > absolute comparison**: Reviewers care more about fair comparison across our own configs (a–d) under identical conditions than matching absolute numbers from a differently-scaled setup.

## 3. Statistical Robustness

| Parameter | Value |
|-----------|-------|
| Random seeds | 5 (42, 123, 456, 789, 1024) |
| Total experiment runs | 40 (4 configs × 5 seeds × 2 datasets) |
| Reporting format | mean ± std across seeds |
| Statistical test | Paired t-test between configs (b) and (d) |
| Significance threshold | p < 0.05 |

Seeds control:
- Dirichlet partitioning
- Client selection order
- Model weight initialisation

## 4. Energy Measurement

### Method
- CodeCarbon on the host machine
- GPU power draw tracked via NVIDIA NVML (CUDA device 0)
- Per-round energy measured as kWh consumed during that round's training

### Limitation
Since all experiments run on the same physical GPU, per-config energy measurements are from separate sequential runs — not concurrent. This is the standard approach for local simulation research.

### Sensitivity check
Config (b) is run twice with identical seeds. We assert <5% variance in energy measurements between the two runs to validate measurement consistency.

## 5. Carbon Data Source

- **Primary**: UK Carbon Intensity API (free, no auth, real data)
  - 14 GB DNO regions, half-hourly resolution
  - Real-time + 48–96hr forecasts
- **Fallback**: Synthetic generator with 5 regional profiles
  - Used for CI/offline testing
  - Diurnal cycles, seasonal variation, autocorrelated wind patterns
- **Experiment mapping**: Each FL round maps to one half-hour period in the carbon time series, giving realistic temporal variation across 100 rounds (= 50 simulated hours)

## 6. Novel Metric: CAAPKWH

```
CAAPKWH = accuracy × (1 - CI_normalized) / energy_kWh

where:
  CI_normalized = avg_carbon_intensity / max_carbon_intensity ∈ [0, 1]
  accuracy = final test accuracy ∈ [0, 1]  
  energy_kWh = total energy consumed during training
```

This composite metric uniquely rewards systems that:
1. Achieve high accuracy ✓
2. Use less energy ✓
3. Train during low-carbon grid windows ✓

Config (d) CarbonSched-FL should outperform (b) CAMA-alone because carbon-aware scheduling shifts training to low-carbon windows, reducing CI_normalized while maintaining similar accuracy and energy.

## 7. K8s Deployment: KinD

KinD (Kubernetes in Docker) is used over minikube because:
- Lighter-weight, faster to spin up/tear down
- Supports multi-node simulation inside Docker
- Ideal for simulating multiple "client" pods on a single machine
- No GPU passthrough needed (FL training runs on host GPU, K8s handles pod lifecycle)

Cluster configuration: 1 control-plane + 3 workers, each labeled with a carbon region (solar, wind, mixed).
