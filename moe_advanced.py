"""
Advanced MoE analysis:
1. Load balancing strategies (none, aux_loss, noise, capacity_rebalance)
2. Quality vs compute tradeoff (effective tokens vs FLOPs)
3. Expert utilization heatmaps
4. Optimal configuration finder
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


# ═══════════════════════════════════════════════════════════════════════════
# Gate with load balancing strategies
# ═══════════════════════════════════════════════════════════════════════════

def route_tokens(gate_logits, n_experts, top_k, capacity_factor, strategy="none"):
    """
    Route tokens to experts with different balancing strategies.

    Strategies:
    - none: vanilla top-K
    - noise: add noise to logits before routing
    - temperature: raise softmax temperature
    - penalty: subtract running count penalty from logits
    """
    n_tokens = gate_logits.shape[0]

    if strategy == "noise":
        gate_logits = gate_logits + torch.randn_like(gate_logits) * 1.0

    if strategy == "temperature":
        gate_logits = gate_logits / 2.0

    if strategy == "penalty":
        # Progressive penalty: as an expert accumulates tokens, penalize it
        expert_running_count = torch.zeros(n_experts)
        penalty_weight = 0.5

        all_topk_ids = []
        all_topk_weights = []
        expert_counts = torch.zeros(n_experts, dtype=torch.long)
        tokens_per_expert = max(1, top_k * n_tokens / n_experts)
        expert_capacity = int(capacity_factor * tokens_per_expert)
        dropped_mask = torch.zeros(n_tokens, dtype=torch.bool)

        for t in range(n_tokens):
            adjusted = gate_logits[t] - penalty_weight * expert_running_count
            probs = F.softmax(adjusted, dim=-1)
            vals, ids = torch.topk(probs, top_k)
            weights = vals / (vals.sum() + 1e-10)

            all_topk_ids.append(ids)
            all_topk_weights.append(weights)

            all_dropped = True
            for k_idx in range(top_k):
                eid = ids[k_idx].item()
                if expert_counts[eid] < expert_capacity:
                    expert_counts[eid] += 1
                    expert_running_count[eid] += 1
                    all_dropped = False
            if all_dropped:
                dropped_mask[t] = True

        topk_ids = torch.stack(all_topk_ids)
        topk_weights = torch.stack(all_topk_weights)

        return {
            "topk_ids": topk_ids,
            "topk_weights": topk_weights,
            "expert_counts": expert_counts,
            "dropped_mask": dropped_mask,
            "expert_capacity": expert_capacity,
        }

    # Standard routing for none/noise/temperature
    gate_probs = F.softmax(gate_logits, dim=-1)
    topk_vals, topk_ids = torch.topk(gate_probs, top_k, dim=-1)
    topk_weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-10)

    tokens_per_expert = max(1, top_k * n_tokens / n_experts)
    expert_capacity = int(capacity_factor * tokens_per_expert)

    expert_counts = torch.zeros(n_experts, dtype=torch.long)
    dropped_mask = torch.zeros(n_tokens, dtype=torch.bool)

    for t in range(n_tokens):
        all_dropped = True
        for k_idx in range(top_k):
            eid = topk_ids[t, k_idx].item()
            if expert_counts[eid] < expert_capacity:
                expert_counts[eid] += 1
                all_dropped = False
        if all_dropped:
            dropped_mask[t] = True

    return {
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
        "expert_counts": expert_counts,
        "dropped_mask": dropped_mask,
        "expert_capacity": expert_capacity,
    }


def compute_metrics(result, n_experts, n_tokens, top_k):
    counts = result["expert_counts"].float()
    n_dropped = result["dropped_mask"].sum().item()
    drop_rate = n_dropped / n_tokens
    mean_load = counts.mean().item()
    cv = (counts.std() / mean_load).item() if mean_load > 0 else 0

    sorted_counts = torch.sort(counts, descending=True).values
    total = counts.sum().item()
    top1_frac = sorted_counts[0].item() / total if total > 0 else 0
    top2_frac = sorted_counts[:2].sum().item() / total if total > 0 else 0

    # Effective quality: fraction of tokens NOT dropped
    quality = 1.0 - drop_rate

    # Compute cost: proportional to top_k * n_tokens_processed
    tokens_processed = n_tokens - n_dropped
    compute_cost = top_k * tokens_processed

    # Expert utilization: fraction of experts that received > 0 tokens
    active_experts = (counts > 0).sum().item()
    utilization = active_experts / n_experts

    return {
        "drop_rate": drop_rate,
        "cv_load": cv,
        "top1_expert_frac": top1_frac,
        "top2_expert_frac": top2_frac,
        "quality": quality,
        "compute_cost": compute_cost,
        "utilization": utilization,
        "active_experts": active_experts,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Token distribution generators
# ═══════════════════════════════════════════════════════════════════════════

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


def main():
    N_TOKENS = 4096
    N_EXPERTS = 16
    TOP_K = 2

    DISTRIBUTIONS = [
        ("uniform", gen_uniform, {}),
        ("skewed_2hot", gen_skewed, {"hot": 2}),
        ("zipf_1.5", gen_zipf, {"alpha": 1.5}),
    ]

    STRATEGIES = ["none", "noise", "temperature", "penalty"]
    CAPACITY_FACTORS = [1.0, 1.25, 1.5, 2.0, 3.0, 4.0]

    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_tokens": N_TOKENS,
        "n_experts": N_EXPERTS,
        "top_k": TOP_K,
    }
    print(json.dumps(metadata, indent=2))

    rows = []

    for dist_name, dist_fn, dist_kwargs in DISTRIBUTIONS:
        logits = dist_fn(N_TOKENS, N_EXPERTS, **dist_kwargs)

        for strategy in STRATEGIES:
            for cap in CAPACITY_FACTORS:
                result = route_tokens(logits.clone(), N_EXPERTS, TOP_K, cap, strategy)
                metrics = compute_metrics(result, N_EXPERTS, N_TOKENS, TOP_K)

                row = {
                    "distribution": dist_name,
                    "strategy": strategy,
                    "capacity_factor": cap,
                    "n_tokens": N_TOKENS,
                    "n_experts": N_EXPERTS,
                    "top_k": TOP_K,
                    **metrics,
                }
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "advanced_moe.csv"), index=False)

    # ── Analysis ──────────────────────────────────────────────────────────

    print(f"\n{'='*60}")
    print("STRATEGY COMPARISON (mean across capacity factors)")
    print(f"{'='*60}")

    for dist in df["distribution"].unique():
        print(f"\n--- {dist} ---")
        sub = df[df["distribution"] == dist]
        summary = sub.groupby("strategy")[["drop_rate", "cv_load", "quality", "utilization"]].mean().round(3)
        print(summary.to_string())

    print(f"\n{'='*60}")
    print("BEST STRATEGY PER DISTRIBUTION (lowest drop rate at cap=1.25)")
    print(f"{'='*60}")

    for dist in df["distribution"].unique():
        sub = df[(df["distribution"] == dist) & (df["capacity_factor"] == 1.25)]
        best = sub.loc[sub["drop_rate"].idxmin()]
        print(
            f"  {dist:15s}: best={best['strategy']:12s}  "
            f"drop={best['drop_rate']:.3f}  cv={best['cv_load']:.3f}  "
            f"quality={best['quality']:.3f}"
        )

    print(f"\n{'='*60}")
    print("QUALITY vs COMPUTE COST")
    print(f"{'='*60}")

    for dist in df["distribution"].unique():
        sub = df[(df["distribution"] == dist) & (df["strategy"] == "penalty")]
        print(f"\n{dist} (penalty strategy):")
        for _, r in sub.iterrows():
            print(
                f"  cap={r['capacity_factor']:.2f}  "
                f"quality={r['quality']:.3f}  "
                f"compute={r['compute_cost']:.0f}  "
                f"util={r['utilization']:.3f}"
            )

    # ── Plots ─────────────────────────────────────────────────────────────

    STRAT_COLORS = {
        "none": "#E74C3C",
        "noise": "#F1C40F",
        "temperature": "#3498DB",
        "penalty": "#2ECC71",
    }

    # Plot 1: Drop rate by strategy for each distribution
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, dist in zip(axes, df["distribution"].unique()):
        sub = df[df["distribution"] == dist]
        for strat in STRATEGIES:
            s = sub[sub["strategy"] == strat].sort_values("capacity_factor")
            ax.plot(s["capacity_factor"], s["drop_rate"],
                    marker="o", linewidth=2, color=STRAT_COLORS[strat], label=strat)
        ax.set_xlabel("Capacity factor")
        ax.set_ylabel("Drop rate")
        ax.set_title(dist)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    plt.suptitle("Token drop rate by balancing strategy", y=1.02)
    plt.tight_layout()
    plt.savefig("plots/strategy_comparison.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("\nplot: plots/strategy_comparison.png")

    # Plot 2: Quality vs compute cost (Pareto)
    fig, ax = plt.subplots(figsize=(10, 6))
    for dist in df["distribution"].unique():
        sub = df[(df["distribution"] == dist) & (df["strategy"] == "penalty")]
        ax.plot(sub["compute_cost"], sub["quality"],
                marker="o", linewidth=2, label=dist)
        for _, r in sub.iterrows():
            ax.annotate(f"cap={r['capacity_factor']:.1f}",
                        (r["compute_cost"], r["quality"]),
                        textcoords="offset points", xytext=(4, 4), fontsize=7)

    ax.set_xlabel("Compute cost (tokens × top_k)")
    ax.set_ylabel("Quality (1 - drop_rate)")
    ax.set_title("Quality vs compute cost (Pareto frontier)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig("plots/quality_vs_compute.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("plot: plots/quality_vs_compute.png")

    # Plot 3: Expert utilization heatmap
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, dist in zip(axes, df["distribution"].unique()):
        sub = df[df["distribution"] == dist]
        pivot = sub.pivot_table(index="strategy", columns="capacity_factor",
                                values="utilization", aggfunc="mean")
        im = ax.imshow(pivot.values, aspect="auto", cmap="YlGn", vmin=0, vmax=1)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"{c:.1f}" for c in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_xlabel("Capacity factor")
        ax.set_title(f"{dist}")
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                ax.text(j, i, f"{pivot.values[i, j]:.2f}",
                        ha="center", va="center", fontsize=9)
        plt.colorbar(im, ax=ax, label="Expert utilization")

    plt.suptitle("Expert utilization by strategy and capacity factor", y=1.02)
    plt.tight_layout()
    plt.savefig("plots/utilization_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("plot: plots/utilization_heatmap.png")

    # Plot 4: Load imbalance comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    for strat in STRATEGIES:
        sub = df[(df["distribution"] == "zipf_1.5") & (df["strategy"] == strat)]
        sub = sub.sort_values("capacity_factor")
        ax.plot(sub["capacity_factor"], sub["cv_load"],
                marker="o", linewidth=2, color=STRAT_COLORS[strat], label=strat)
    ax.set_xlabel("Capacity factor")
    ax.set_ylabel("Load imbalance (CV)")
    ax.set_title("Load imbalance by strategy (Zipf 1.5 distribution)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig("plots/cv_by_strategy.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("plot: plots/cv_by_strategy.png")

    print(f"\nSaved: {RESULTS_DIR}/advanced_moe.csv")


if __name__ == "__main__":
    main()
