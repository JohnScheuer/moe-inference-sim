"""
MoE Inference Simulator

Simulates Mixture-of-Experts routing, load balancing, and token dropping
under different configurations.

Models the core tradeoffs of MoE inference:
- Expert load imbalance
- Token dropping from capacity overflow
- Hot expert concentration
- Throughput vs quality (capacity factor)
"""

import json
import math
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("plots", exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# MoE Gate implementations
# ═══════════════════════════════════════════════════════════════════════════

class TopKGate:
    """Standard top-K gating with optional noise and load balancing loss."""

    def __init__(self, n_experts, top_k, capacity_factor=1.25, noise_std=0.0):
        self.n_experts = n_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor
        self.noise_std = noise_std

    def route(self, gate_logits):
        """
        gate_logits: [batch * seq_len, n_experts]
        Returns: expert_assignments, gate_weights, metadata
        """
        n_tokens = gate_logits.shape[0]

        if self.noise_std > 0:
            noise = torch.randn_like(gate_logits) * self.noise_std
            gate_logits = gate_logits + noise

        gate_probs = F.softmax(gate_logits, dim=-1)
        topk_vals, topk_ids = torch.topk(gate_probs, self.top_k, dim=-1)

        # Normalize top-k weights
        topk_weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-10)

        # Compute capacity per expert
        tokens_per_expert = min(1, self.top_k) * n_tokens / self.n_experts
        expert_capacity = int(self.capacity_factor * tokens_per_expert)

        # Count tokens per expert
        expert_counts = torch.zeros(self.n_experts, dtype=torch.long)
        dropped_mask = torch.zeros(n_tokens, dtype=torch.bool)

        for token_idx in range(n_tokens):
            all_dropped = True
            for k in range(self.top_k):
                expert_id = topk_ids[token_idx, k].item()
                if expert_counts[expert_id] < expert_capacity:
                    expert_counts[expert_id] += 1
                    all_dropped = False
            if all_dropped:
                dropped_mask[token_idx] = True

        return {
            "topk_ids": topk_ids,
            "topk_weights": topk_weights,
            "expert_counts": expert_counts,
            "dropped_mask": dropped_mask,
            "gate_probs": gate_probs,
            "expert_capacity": expert_capacity,
        }


# ═══════════════════════════════════════════════════════════════════════════
# Token distribution generators
# ═══════════════════════════════════════════════════════════════════════════

def generate_uniform_logits(n_tokens, n_experts):
    """Uniform random gate logits — no expert preference."""
    return torch.randn(n_tokens, n_experts)


def generate_skewed_logits(n_tokens, n_experts, hot_experts=2, temperature=0.5):
    """Skewed logits that favor a few hot experts."""
    logits = torch.randn(n_tokens, n_experts) * temperature
    for i in range(hot_experts):
        logits[:, i] += 2.0  # bias toward first few experts
    return logits


def generate_zipf_logits(n_tokens, n_experts, alpha=1.2):
    """Zipfian popularity distribution across experts."""
    logits = torch.randn(n_tokens, n_experts) * 0.3
    zipf_weights = torch.tensor([1.0 / (i + 1) ** alpha for i in range(n_experts)])
    logits += zipf_weights.unsqueeze(0) * 3.0
    return logits


# ═══════════════════════════════════════════════════════════════════════════
# Analysis functions
# ═══════════════════════════════════════════════════════════════════════════

def compute_load_balance_metrics(expert_counts, n_experts):
    """Compute load balance metrics."""
    counts = expert_counts.float()
    mean_load = counts.mean().item()
    std_load = counts.std().item()
    cv = std_load / mean_load if mean_load > 0 else 0

    max_load = counts.max().item()
    min_load = counts.min().item()
    imbalance_ratio = max_load / min_load if min_load > 0 else float("inf")

    # Top-expert concentration
    sorted_counts = torch.sort(counts, descending=True).values
    total = counts.sum().item()
    top1_frac = sorted_counts[0].item() / total if total > 0 else 0
    top2_frac = sorted_counts[:2].sum().item() / total if total > 0 else 0
    top4_frac = sorted_counts[:min(4, n_experts)].sum().item() / total if total > 0 else 0

    return {
        "mean_load": mean_load,
        "std_load": std_load,
        "cv_load": cv,
        "max_load": max_load,
        "min_load": min_load,
        "imbalance_ratio": imbalance_ratio,
        "top1_expert_frac": top1_frac,
        "top2_expert_frac": top2_frac,
        "top4_expert_frac": top4_frac,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Main sweep
# ═══════════════════════════════════════════════════════════════════════════

def run_sweep():
    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    print(json.dumps(metadata, indent=2))

    N_TOKENS = 4096
    N_EXPERTS_LIST = [8, 16, 32, 64]
    TOP_K_LIST = [1, 2, 4]
    CAPACITY_FACTORS = [1.0, 1.25, 1.5, 2.0, 4.0]
    DISTRIBUTIONS = [
        ("uniform", generate_uniform_logits, {}),
        ("skewed_2hot", generate_skewed_logits, {"hot_experts": 2}),
        ("skewed_4hot", generate_skewed_logits, {"hot_experts": 4}),
        ("zipf_1.0", generate_zipf_logits, {"alpha": 1.0}),
        ("zipf_1.5", generate_zipf_logits, {"alpha": 1.5}),
        ("zipf_2.0", generate_zipf_logits, {"alpha": 2.0}),
    ]

    rows = []
    total_configs = len(N_EXPERTS_LIST) * len(TOP_K_LIST) * len(CAPACITY_FACTORS) * len(DISTRIBUTIONS)
    config_idx = 0

    for n_experts in N_EXPERTS_LIST:
        for top_k in TOP_K_LIST:
            if top_k > n_experts:
                continue

            for cap_factor in CAPACITY_FACTORS:
                for dist_name, dist_fn, dist_kwargs in DISTRIBUTIONS:
                    config_idx += 1

                    gate = TopKGate(n_experts, top_k, cap_factor)
                    logits = dist_fn(N_TOKENS, n_experts, **dist_kwargs)
                    result = gate.route(logits)

                    n_dropped = result["dropped_mask"].sum().item()
                    drop_rate = n_dropped / N_TOKENS

                    balance = compute_load_balance_metrics(result["expert_counts"], n_experts)

                    row = {
                        "n_tokens": N_TOKENS,
                        "n_experts": n_experts,
                        "top_k": top_k,
                        "capacity_factor": cap_factor,
                        "distribution": dist_name,
                        "expert_capacity": result["expert_capacity"],
                        "n_dropped": n_dropped,
                        "drop_rate": drop_rate,
                        **balance,
                    }
                    rows.append(row)

                    if config_idx % 50 == 0 or config_idx == total_configs:
                        print(f"  [{config_idx}/{total_configs}] n_exp={n_experts} k={top_k} cap={cap_factor} dist={dist_name} drop={drop_rate:.3f} cv={balance['cv_load']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "moe_sweep.csv"), index=False)

    with open(os.path.join(RESULTS_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nTotal configs: {len(df)}")
    print(f"Saved: {RESULTS_DIR}/moe_sweep.csv")

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    print("\n--- Drop rate by distribution and capacity factor ---")
    pivot = df.groupby(["distribution", "capacity_factor"])["drop_rate"].mean().unstack()
    print(pivot.round(3).to_string())

    print("\n--- Load imbalance (CV) by distribution ---")
    cv = df.groupby("distribution")["cv_load"].mean().sort_values(ascending=False)
    print(cv.round(3).to_string())

    print("\n--- Top-1 expert concentration by distribution ---")
    top1 = df.groupby("distribution")["top1_expert_frac"].mean().sort_values(ascending=False)
    print(top1.round(3).to_string())

    print("\n--- Drop rate by top_k ---")
    drop_by_k = df.groupby("top_k")["drop_rate"].mean()
    print(drop_by_k.round(3).to_string())

    return df


if __name__ == "__main__":
    run_sweep()
