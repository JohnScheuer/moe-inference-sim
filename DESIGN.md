# Design — moe-inference-sim

For findings and usage, see [README.md](README.md).

---

## Objective

Simulate MoE expert routing at inference time across three dimensions:

1. Token-level routing and capacity enforcement
2. Load balancing strategies
3. Expert parallelism across GPU shards

---

## Architecture

~~~text
Token batch (4096 tokens)
    |
    v
Gate logits (per-token expert scores)
    |
    v
Routing strategy (none / noise / temperature / penalty)
    |
    v
Top-K selection + capacity enforcement
    |
    v
Expert assignment
    |
    +--> Token dropping analysis
    +--> Load balance metrics (CV, concentration)
    +--> Expert parallelism simulation
         |
         v
         Shard load distribution
         |
         v
         Parallel efficiency
         Shard imbalance
         Memory per shard
~~~

---

## Gate Implementation

Standard top-K gating:

1. Compute softmax over expert logits per token
2. Select top-K experts with highest probability
3. Normalize top-K weights
4. Enforce capacity per expert
5. Tokens exceeding all experts' capacity are dropped

---

## Load Balancing Strategies

### none
Vanilla top-K routing. No modification to logits.

### noise
Add Gaussian noise (std=1.0) to gate logits before softmax.
Randomly perturbs routing to spread load.

### temperature
Divide logits by 2.0 before softmax.
Flattens the probability distribution but doesn't change rankings.

### penalty
Progressive penalty on overloaded experts:
- Track running token count per expert
- Subtract `penalty_weight × running_count` from logits before routing
- Dynamically steers tokens away from overloaded experts

---

## Expert Parallelism Model

Each GPU shard gets `n_experts / n_shards` experts.
Shard load = sum of tokens assigned to that shard's experts.

**Batch latency = max shard load** (slowest shard determines overall latency).

Parallel efficiency = ideal_per_shard / max_shard_load.
When efficiency < 1.0, some shards are idle waiting for the straggler.

---

## Memory Model

Each expert has a fixed parameter size.
Total model = n_experts x expert_size.
Memory per shard = experts_per_shard x expert_size.

Tested against GPU VRAM limits:
- RTX 2070: 8 GB
- RTX 3090: 24 GB
- A100: 40 GB / 80 GB
- H100: 80 GB

---

## Token Distributions

### Uniform
All experts equally likely. Best case for load balance.

### Skewed (2-hot, 4-hot)
A few experts biased with higher logits.
Models common-pattern specialization.

### Zipf
Power-law popularity distribution.
Most realistic: real MoE routing often shows Zipfian patterns.

---

## Key Design Insight

The penalty strategy works because it creates a feedback loop:
- overloaded expert → penalty increases → next tokens routed elsewhere
- underloaded expert → no penalty → attracts more tokens

This is computationally cheap (no gradient computation) and
achieves near-perfect load balance at inference time.

---

## File Structure

~~~text
moe-inference-sim/
├── moe_simulator.py       # Base sweep (360 configs)
├── moe_advanced.py        # Strategy comparison
├── moe_serving_sim.py     # Expert parallelism + memory
├── plot_moe.py            # Visualization
├── README.md
├── DESIGN.md
├── LICENSE
├── requirements.txt
├── results/
└── plots/
~~~
