# moe-inference-sim

**Author:** João Felipe De Souza

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C?style=flat-square&logo=pytorch)
![Platform](https://img.shields.io/badge/Platform-WSL%20%7C%20Linux-lightgrey?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## Overview

Discrete-event simulator for **Mixture-of-Experts (MoE) inference routing**,
covering expert load balance, token dropping, hot expert concentration,
load balancing strategies, and expert parallelism across GPU shards.

For architecture details, see [DESIGN.md](DESIGN.md).

---

## Why This Matters

MoE is the architecture behind Mixtral, GPT-4, and Gemini.
The core inference challenge: not all experts receive equal load.

Without load balancing:
- token drop rates reach 76%
- expert parallelism efficiency drops to 19%
- 81% of GPU capacity sits idle

This simulator quantifies these tradeoffs and shows which strategies work.

---

## Three Benchmark Layers

### Layer 1 — Configuration Sweep (360 configs)
- Experts: 8, 16, 32, 64
- Top-K: 1, 2, 4
- Capacity factors: 1.0, 1.25, 1.5, 2.0, 4.0
- Distributions: uniform, skewed (2/4 hot), Zipf (alpha 1.0/1.5/2.0)

### Layer 2 — Load Balancing Strategies
- **none**: vanilla top-K routing
- **noise**: Gaussian noise on gate logits
- **temperature**: raised softmax temperature
- **penalty**: progressive penalty on overloaded experts

### Layer 3 — Expert Parallelism Simulation
- Experts distributed across 1, 2, 4, 8 GPU shards
- Batch latency = slowest shard (straggler effect)
- Parallel efficiency = ideal / actual shard utilization
- Memory per shard analysis for RTX 2070 / A100 / H100

---

## Key Findings

### Finding 1 — Token dropping is catastrophic without balancing

Drop rate at capacity_factor=1.0 (no balancing):

| Distribution | Drop rate |
|---|---:|
| uniform | 41.4% |
| skewed_2hot | 76.6% |
| zipf_1.0 | 76.5% |

### Finding 2 — Penalty routing eliminates token dropping

Mean drop rate across all capacity factors:

| Strategy | Uniform | Skewed 2-hot | Zipf 1.5 |
|---|---:|---:|---:|
| none | 0.0% | **69.3%** | **54.0%** |
| noise | 0.1% | 18.6% | 3.7% |
| temperature | 0.0% | 69.3% | 54.0% |
| **penalty** | **0.0%** | **0.0%** | **0.0%** |

### Finding 3 — Penalty reduces load imbalance by 800x

| Strategy | Skewed CV | Zipf CV |
|---|---:|---:|
| none | 2.421 | 1.908 |
| **penalty** | **0.003** | **0.003** |

### Finding 4 — Temperature scaling has zero effect

Temperature produces identical results to vanilla because
uniformly scaling logits doesn't change relative expert rankings.

### Finding 5 — Hot expert concentration is severe under Zipf

Without balancing, fraction of all tokens going to the busiest expert:

| Distribution | Top-1 expert fraction |
|---|---:|
| uniform | 6.1% |
| skewed_2hot | 29.0% |
| zipf_1.0 | **45.7%** |

### Finding 6 — Vanilla routing wastes 81% of GPU capacity on 8 shards

Expert parallelism with 16 experts, 8 GPU shards, Zipf distribution:

| Strategy | Parallel efficiency | Shard imbalance |
|---|---:|---:|
| vanilla | **19.3%** | **56.89x** |
| **penalty** | **99.4%** | **1.01x** |

Vanilla routing on 8 GPUs performs roughly like penalty routing on 1.5 GPUs.

### Finding 7 — Penalty routing achieves near-perfect parallelism everywhere

Skewed distribution, 4 shards:
- Vanilla: 27.4% efficiency, 33.30x imbalance
- Penalty: 99.8% efficiency, 1.00x imbalance

Even with 8 shards under the most skewed distributions,
penalty routing maintains >99% parallel efficiency.

---

## Main Conclusion

MoE inference routing without load balancing is broken at every level:

1. **Token dropping**: up to 76% of tokens lost
2. **Load imbalance**: CV > 2.4 (most experts idle)
3. **Expert parallelism**: 81% of GPU capacity wasted

A simple **progressive penalty** at routing time fixes all three:

1. **Zero token dropping** on all distributions
2. **CV = 0.003** (near-perfect balance)
3. **99.4% parallel efficiency** on 8 shards

This is why production MoE systems use auxiliary balancing mechanisms.

---

## Results Files

| File | Description |
|---|---|
| results/moe_sweep.csv | 360-config base sweep |
| results/advanced_moe.csv | Strategy comparison |
| results/expert_parallelism.csv | Shard efficiency analysis |
| results/memory_analysis.csv | Memory per shard |
| results/metadata.json | Configuration |

## Plots

| File | Description |
|---|---|
| plots/drop_rate_vs_capacity.png | Drop rate vs capacity factor |
| plots/load_imbalance.png | CV by distribution |
| plots/expert_concentration.png | Hot expert fractions |
| plots/drop_rate_vs_experts.png | Drop rate vs number of experts |
| plots/drop_rate_vs_topk.png | Drop rate vs top-K |
| plots/strategy_comparison.png | Drop rate by strategy |
| plots/quality_vs_compute.png | Quality vs compute Pareto |
| plots/utilization_heatmap.png | Expert utilization |
| plots/cv_by_strategy.png | Load imbalance by strategy |
| plots/parallel_efficiency.png | Parallelism efficiency |
| plots/memory_per_shard.png | Memory requirements |
| plots/efficiency_improvement.png | Efficiency gain from penalty |

---

## Repository Structure

~~~text
moe-inference-sim/
├── moe_simulator.py
├── moe_advanced.py
├── moe_serving_sim.py
├── plot_moe.py
├── README.md
├── DESIGN.md
├── LICENSE
├── requirements.txt
├── results/
└── plots/
~~~

---

## How to Run

~~~bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python3 moe_simulator.py        # base sweep
python3 moe_advanced.py         # strategy comparison
python3 moe_serving_sim.py      # expert parallelism
python3 plot_moe.py             # base plots
~~~

---

## Limitations

- Simulation only (no real MoE model inference)
- No communication overhead between shards modeled
- Penalty strategy is approximate (real aux loss uses gradients)
- No sequence-level routing dynamics
- Static token distributions per batch

---

## References

- Fedus et al., Switch Transformers (2022)
- Jiang et al., Mixtral of Experts (2024)
- Lepikhin et al., GShard (2020)
