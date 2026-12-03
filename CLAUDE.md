# CLAUDE.md — CarbonSched-FL

## Overview
**CarbonSched-FL** couples multi-signal Federated Learning client selection (regional carbon intensity, JSD data novelty, anti-starvation staleness) with a Kubernetes mutating admission webhook for temporal round deferral and spatial pod relocation.

## Critical Architectural Invariants
1. **Switchable BatchNorm (SBN)**: Ordered Dropout widths `w in {0.25, 0.50, 0.75, 1.00}` maintain separate running stats and affine parameters; `aggregation.py` must aggregate `BN_w` strictly across clients that trained at width `w`, followed by `calibrate_bn` before global evaluation.
2. **Anti-Starvation Client Utility**: Linear staleness `S(i,t) = min(1.0, delta_t / N)` with weights `(carbon=0.35, data=0.25, staleness=0.40)` prevents minority-class client starvation under Dirichlet non-IID (`alpha=0.5`).
3. **Carbon Accounting**: `effective_ci_raw` must track the CI of the node where the pod actually ran (post-relocation), not the global average.

## Verification Commands
```bash
python -m compileall -q fl_core experiments carbon_data scheduler
python -m experiments.run_experiment --config e_carbonsched_algo --dataset cifar10 --seed 42 --rounds 2
```
