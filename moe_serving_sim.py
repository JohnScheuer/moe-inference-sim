"""
MoE serving simulation:
1. Expert parallelism: how load distributes across GPU shards
2. Latency model: slowest expert determines batch latency
3. Memory analysis: all experts must fit in VRAM
4. Optimal shard count finder
"""

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("plots", exist_ok=True)

N_TOKENS = 4096


def gen_uniform(n_tokens, n_experts):
    return torch.randn(n_tokens, n_experts)

def gen_skewed(n_tokens, n_experts, hot=2):
    logits = torch.randn(n_tokens, n_experts) * 0.5
    for i in range(hot):
        logits[:, i] += 2.0
    return logits

def gen_zipf(n_tokens, n_experts, alpha=1.5):
    logits = torch.randn(n_tokens, n_experts) * 0.3
    weights = torch.tensor([1.0 / (i + 1) ** alpha for i in range(n_experts)])
    logits += weights.unsqueeze(0) * 3.0
    return logits


def route_with_penalty(gate_logits, n_experts, top_k, capacity_factor):
    """Best routing strategy from previous analysis."""
    n_tokens = gate_logits.shape[0]
    expert_running_count = torch.zeros(n_experts)
    penalty_weight = 0.5

    expert_counts = torch.zeros(n_experts, dtype=torch.long)
    tokens_per_expert = max(1, top_k * n_tokens / n_experts)
    expert_capacity = int(capacity_factor * tokens_per_expert)

    for t in range(n_tokens):
        adjusted = gate_logits[t] - penalty_weight * expert_running_count
        probs = F.softmax(adjusted, dim=-1)
        _, ids = torch.topk(probs, top_k)

        for k_idx in range(top_k):
            eid = ids[k_idx].item()
            if expert_counts[eid] < expert_capacity:
                expert_counts[eid] += 1
                expert_running_count[eid] += 1

    return expert_counts


def route_vanilla(gate_logits, n_experts, top_k, capacity_factor):
    """Vanilla top-K routing."""
    n_tokens = gate_logits.shape[0]
    gate_probs = F.softmax(gate_logits, dim=-1)
    _, topk_ids = torch.topk(gate_probs, top_k, dim=-1)

    tokens_per_expert = max(1, top_k * n_tokens / n_experts)
    expert_capacity = int(capacity_factor * tokens_per_expert)

    expert_counts = torch.zeros(n_experts, dtype=torch.long)
    for t in range(n_tokens):
        for k_idx in range(top_k):
            eid = topk_ids[t, k_idx].item()
            if expert_counts[eid] < expert_capacity:
                expert_counts[eid] += 1

    return expert_counts


# ═══════════════════════════════════════════════════════════════════════════
# Expert Parallelism Simulation
# ═══════════════════════════════════════════════════════════════════════════

def simulate_expert_parallelism(expert_counts, n_experts, n_shards):
    """
    Simulate distributing experts across GPU shards.
    Each shard gets n_experts/n_shards experts.
    Batch latency = max shard load (slowest shard determines latency).
    """
    experts_per_shard = n_experts // n_shards
    shard_loads = []

    for shard_idx in range(n_shards):
        start = shard_idx * experts_per_shard
        end = start + experts_per_shard
        shard_load = expert_counts[start:end].sum().item()
        shard_loads.append(shard_load)

    shard_loads = np.array(shard_loads)
    max_load = shard_loads.max()
    min_load = shard_loads.min()
    mean_load = shard_loads.mean()

    # Latency is proportional to max shard load
    # Ideal latency would be total_tokens / n_shards
    total_tokens = expert_counts.sum().item()
    ideal_per_shard = total_tokens / n_shards

    efficiency = ideal_per_shard / max_load if max_load > 0 else 0
    imbalance = max_load / min_load if min_load > 0 else float("inf")

    return {
        "n_shards": n_shards,
        "shard_loads": shard_loads,
        "max_shard_load": max_load,
        "min_shard_load": min_load,
        "mean_shard_load": mean_load,
        "ideal_per_shard": ideal_per_shard,
        "parallel_efficiency": efficiency,
        "shard_imbalance": imbalance,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Memory Analysis
# ═══════════════════════════════════════════════════════════════════════════

def compute_memory_analysis(n_experts, expert_size_mb, n_shards):
    """
    Compute memory requirements per shard.
    All experts assigned to a shard must fit in VRAM.
    """
    experts_per_shard = n_experts // n_shards
    memory_per_shard_mb = experts_per_shard * expert_size_mb

    # Example GPU VRAM limits
    gpu_configs = {
        "RTX_2070_8GB": 8192,
        "RTX_3090_24GB": 24576,
        "A100_40GB": 40960,
        "A100_80GB": 81920,
        "H100_80GB": 81920,
    }

    fits = {}
    for gpu_name, vram_mb in gpu_configs.items():
        fits[gpu_name] = memory_per_shard_mb <= vram_mb

    return {
        "experts_per_shard": experts_per_shard,
        "memory_per_shard_mb": memory_per_shard_mb,
        "fits": fits,
    }


def main():
    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_tokens": N_TOKENS,
    }
    print(json.dumps(metadata, indent=2))

    CONFIGS = [
        {"n_experts": 8, "top_k": 2, "expert_size_mb": 1000},
        {"n_experts": 16, "top_k": 2, "expert_size_mb": 500},
        {"n_experts": 32, "top_k": 2, "expert_size_mb": 250},
        {"n_experts": 64, "top_k": 2, "expert_size_mb": 125},
    ]

    DISTRIBUTIONS = [
        ("uniform", gen_uniform, {}),
        ("skewed_2hot", gen_skewed, {"hot": 2}),
        ("zipf_1.5", gen_zipf, {"alpha": 1.5}),
    ]

    SHARD_COUNTS = [1, 2, 4, 8]
    CAP_FACTOR = 1.5

    parallel_rows = []
    memory_rows = []

    for config in CONFIGS:
        n_experts = config["n_experts"]
        top_k = config["top_k"]
        expert_size_mb = config["expert_size_mb"]

        print(f"\n{'='*60}")
        print(f"n_experts={n_experts}, top_k={top_k}, expert_size={expert_size_mb}MB")
        print(f"{'='*60}")

        for dist_name, dist_fn, dist_kwargs in DISTRIBUTIONS:
            logits = dist_fn(N_TOKENS, n_experts, **dist_kwargs)

            for strategy, route_fn in [("vanilla", route_vanilla), ("penalty", route_with_penalty)]:
                counts = route_fn(logits.clone(), n_experts, top_k, CAP_FACTOR)

                for n_shards in SHARD_COUNTS:
                    if n_shards > n_experts:
                        continue

                    result = simulate_expert_parallelism(counts, n_experts, n_shards)

                    parallel_rows.append({
                        "n_experts": n_experts,
                        "top_k": top_k,
                        "distribution": dist_name,
                        "strategy": strategy,
                        "n_shards": n_shards,
                        "max_shard_load": result["max_shard_load"],
                        "parallel_efficiency": result["parallel_efficiency"],
                        "shard_imbalance": result["shard_imbalance"],
                    })

                    if n_shards in [1, 4]:
                        print(
                            f"  {dist_name:12s} {strategy:8s} shards={n_shards}: "
                            f"eff={result['parallel_efficiency']:.3f}  "
                            f"imbalance={result['shard_imbalance']:.2f}x"
                        )

        # Memory analysis
        for n_shards in SHARD_COUNTS:
            if n_shards > n_experts:
                continue
            mem = compute_memory_analysis(n_experts, expert_size_mb, n_shards)
            memory_rows.append({
                "n_experts": n_experts,
                "expert_size_mb": expert_size_mb,
                "total_model_mb": n_experts * expert_size_mb,
                "n_shards": n_shards,
                "experts_per_shard": mem["experts_per_shard"],
                "memory_per_shard_mb": mem["memory_per_shard_mb"],
                **{f"fits_{k}": v for k, v in mem["fits"].items()},
            })

    parallel_df = pd.DataFrame(parallel_rows)
    memory_df = pd.DataFrame(memory_rows)

    parallel_df.to_csv(os.path.join(RESULTS_DIR, "expert_parallelism.csv"), index=False)
    memory_df.to_csv(os.path.join(RESULTS_DIR, "memory_analysis.csv"), index=False)

    # ── Summary ───────────────────────────────────────────────────────────

    print(f"\n{'='*60}")
    print("PARALLEL EFFICIENCY: penalty vs vanilla")
    print(f"{'='*60}")

    for dist in ["uniform", "zipf_1.5", "skewed_2hot"]:
        print(f"\n{dist}:")
        for strategy in ["vanilla", "penalty"]:
            sub = parallel_df[
                (parallel_df["distribution"] == dist) &
                (parallel_df["strategy"] == strategy) &
                (parallel_df["n_experts"] == 16)
            ].sort_values("n_shards")
            for _, r in sub.iterrows():
                print(
                    f"  {strategy:8s} shards={int(r['n_shards'])}: "
                    f"eff={r['parallel_efficiency']:.3f}  "
                    f"imbalance={r['shard_imbalance']:.2f}x"
                )

    print(f"\n{'='*60}")
    print("MEMORY REQUIREMENTS")
    print(f"{'='*60}")
    print(memory_df[["n_experts", "n_shards", "memory_per_shard_mb",
                      "fits_RTX_2070_8GB", "fits_A100_40GB", "fits_H100_80GB"
                      ]].to_string(index=False))

    # ── Plots ─────────────────────────────────────────────────────────────

    STRAT_COLORS = {"vanilla": "#E74C3C", "penalty": "#2ECC71"}

    # Plot 1: Parallel efficiency
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, dist in zip(axes, ["uniform", "zipf_1.5", "skewed_2hot"]):
        for strat in ["vanilla", "penalty"]:
            sub = parallel_df[
                (parallel_df["distribution"] == dist) &
                (parallel_df["strategy"] == strat) &
                (parallel_df["n_experts"] == 16)
            ].sort_values("n_shards")
            ax.plot(sub["n_shards"], sub["parallel_efficiency"],
                    marker="o", linewidth=2, color=STRAT_COLORS[strat], label=strat)
        ax.axhline(1.0, color="gray", linestyle="--", alpha=0.5)
        ax.set_xlabel("Number of GPU shards")
        ax.set_ylabel("Parallel efficiency")
        ax.set_title(f"{dist} (16 experts)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_ylim(0, 1.1)

    plt.suptitle("Expert parallelism efficiency: penalty vs vanilla routing", y=1.02)
    plt.tight_layout()
    plt.savefig("plots/parallel_efficiency.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("\nplot: plots/parallel_efficiency.png")

    # Plot 2: Memory per shard
    fig, ax = plt.subplots(figsize=(12, 6))
    for n_exp in [8, 16, 32, 64]:
        sub = memory_df[memory_df["n_experts"] == n_exp].sort_values("n_shards")
        ax.plot(sub["n_shards"], sub["memory_per_shard_mb"] / 1024,
                marker="o", linewidth=2, label=f"{n_exp} experts")

    ax.axhline(8, color="#E74C3C", linestyle="--", alpha=0.7, label="RTX 2070 (8GB)")
    ax.axhline(24, color="#F1C40F", linestyle="--", alpha=0.7, label="RTX 3090 (24GB)")
    ax.axhline(40, color="#3498DB", linestyle="--", alpha=0.7, label="A100 (40GB)")
    ax.axhline(80, color="#2ECC71", linestyle="--", alpha=0.7, label="A100/H100 (80GB)")

    ax.set_xlabel("Number of GPU shards")
    ax.set_ylabel("Memory per shard (GB)")
    ax.set_title("MoE memory requirements by shard count\n(total model = n_experts × expert_size)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, ncol=2)
    ax.set_yscale("log")
    plt.tight_layout()
    plt.savefig("plots/memory_per_shard.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("plot: plots/memory_per_shard.png")

    # Plot 3: Efficiency improvement from penalty
    fig, ax = plt.subplots(figsize=(10, 6))
    for dist in ["uniform", "zipf_1.5", "skewed_2hot"]:
        vanilla = parallel_df[
            (parallel_df["distribution"] == dist) &
            (parallel_df["strategy"] == "vanilla") &
            (parallel_df["n_experts"] == 16)
        ].sort_values("n_shards").reset_index(drop=True)

        penalty = parallel_df[
            (parallel_df["distribution"] == dist) &
            (parallel_df["strategy"] == "penalty") &
            (parallel_df["n_experts"] == 16)
        ].sort_values("n_shards").reset_index(drop=True)

        improvement = penalty["parallel_efficiency"].values / vanilla["parallel_efficiency"].values
        ax.plot(vanilla["n_shards"].values, improvement,
                marker="o", linewidth=2, label=dist)

    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Number of GPU shards")
    ax.set_ylabel("Efficiency improvement (penalty / vanilla)")
    ax.set_title("Parallel efficiency improvement from penalty routing")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig("plots/efficiency_improvement.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("plot: plots/efficiency_improvement.png")

    print(f"\nSaved: {RESULTS_DIR}/expert_parallelism.csv")
    print(f"Saved: {RESULTS_DIR}/memory_analysis.csv")


if __name__ == "__main__":
    main()
