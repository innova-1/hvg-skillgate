# HVG-SkillGate & Tri-Stack: When to Stay Static, Share, or Specialize

[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](pyproject.toml)

Official implementation of **When to Share and When to Specialize: Validation-Gated Residual Learning for Frozen Foundation Models** (`v4.0`), combining:
1. **`TriStackSkillBank` (`hvg_skill_gate/tristack.py`)** — Zero-hyperparameter, strictly proper 3-way convex LOO simplex stacking (**Stay Static / Share Globally / Specialize Locally**) unified for arbitrary **$K \ge 2$** (binary and multi-class/multi-action) decisions with `0` extra per-slot embedding bytes.
2. **`HierarchicalSkillGate` (`hvg_skill_gate/gate.py`)** — Orthogonal safety-constrained binary gate (`S20b`) for asymmetric-cost / multi-tick streaming deployments with explicit operational FPR caps (e.g., full-duplex speech interruption).

<p align="center">
  <img src="figures/fig_tristack_simplex.png" width="95%" alt="Emergent Zero-Hyperparameter Tri-Stack Simplex Weights Across 13 Real Benchmarks"/>
</p>

<p align="center">
  <img src="figures/fig_tristack_minimax_regret.png" width="95%" alt="12-Benchmark Minimax Regret and Calibration Comparison"/>
</p>

## Unified 13-Benchmark Results (`S39` + `S40`, 125,405 Exposures, $K \in \{2, 4, 8, 16\}$)

### A. Zero-Hyperparameter `Tri-Stack` Across All 12 Probabilistic Benchmarks ($K = 2, 4, 8, 16$)

| Method (Deployable Auto) | Mean NLL ↓ | Mean Top-1 ↑ | Worst Top-1 Regret ↓ | Mean ECE ↓ | Binary Mean AUROC ↑ (7 bm) | Binary Worst AUC Regret ↓ | Binary Mean ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `G0_static` (Never Adapt) | 0.8997 | 67.93% | 20.10 pp | 9.00% | 0.8186 | 0.1037 | 7.71% |
| `G1_global_proper` (Pure Share) | 0.7373 | 74.41% | 6.85 pp | 5.40% | 0.8726 | 0.0595 | 2.02% |
| `G2_flat_proper` (Pure Specialize) | 0.6500 | 75.20% | 2.95 pp | 5.16% | 0.8556 | 0.0565 | 1.47% |
| `HVG-SkillGate` (`S20b`, 18 params) | — | — | — | — | 0.8755 | 0.0185 | 6.43% |
| **`Tri-Stack` (Ours, 0 consolidation params)** | **0.6434** | **76.04%** | **0.82 pp** | **5.02%** | **0.8766** | **0.0230** | **1.37%** |
| *`G4_oracle_tristack` (Oracle Route)* | *0.5091* | *79.10%* | *0.08 pp* | *3.82%* | *0.8906* | *0.0096* | *1.08%* |

- **Multi-Class Novel-Class Onboarding (`MedMNIST-16way-LODO`, 27,120 exp):** When an unseen clinic introduces brand-new disease classes (`G0_static` = `0.0%` unseen recall), `Tri-Stack` automatically preserves known clinics (`w_static = 0.44`) while shifting unseen slots to `w_spec = 0.88`, lifting All-16 Top-1 by **`+19.93 pp`** vs. Static (`+5.52 pp` vs. Global) and Unseen Recall by **`+12.89 pp`** vs. Global on non-stationary block-ordered streams.
- **Mechanism & Simplification Audits (`S41`–`S43`, Archived Separately in [`runs/s41_s43_mechanism_audit.json`](runs/s41_s43_mechanism_audit.json)):**
  - **Temporal Continuity on `ASB-8way` (`S41`):** Original 5 streams had only `R = 70` contiguous risk runs; simple `LastRisk` memory reaches `70.9% / 72.2%` Top-1 (`+12 pp` over `Tri-Stack`), and under fully shuffled replays (`R = 3,288`) router purity collapses (`48–54% → 21%`) and plain `Global` beats both `Flat` and `Tri-Stack`. **Autonomous semantic skill discovery on `ASB-8way` is formally retracted.**
  - **Two-Regime Simplification Law (`S42`):** On multi-modality Medical streams, CLIP routing is genuinely input-semantic (`99.3%–99.8%` purity at `ema_window=0` on shuffled streams, whereas 3-step EMA hurts shuffled routing down to `46%`). Under **non-stationary block shifts (`Original`)**, `Tri-Stack` beats fixed 50/50 `FixedAvg_GF`, `Flat`, and `Global` on all 4 minimax summaries (`Worst Top-1 Regret 1.07` vs. `2.65 pp`); under **stationary shuffled streams (`Shuffled_NoEMA`)**, simpler **`FixedAvg_GF` wins** (`Mean NLL 0.3685` vs. `0.3772`, `Worst Top-1 Regret 0.37` vs. `0.82 pp`).
  - **Audio Simplification & Multimodal Channel Anchor (`S43`):** On Audio, `FixedAvg_GF_active` (`82.01%`) matches `S20b` (`82.01%`) and ungated `NoGate` reaches `82.49%` (all 24 primary contrasts cross 0). Exact channel decomposition (`48,200` ticks, `0.0` error) confirms the frozen multimodal gain: `Acoustic-only` (`54.10%` BA) + `LLM-hidden-only` (`78.90%` BA, `14.41%` FPR) → `Joint` (`80.03%` BA, `9.83%` FPR, `−4.58 pp` FPR).
- **Update Clock Fix (`v2.1`):** `TriStackSkillBank` now switches seamlessly from geometric milestones to periodic updates past capacity (fixing the step-`2,216` stall in `v2.0`) and supports `ema_window=0` (`NoEMA`) for interleaved/shuffled deployments.

### B. Safety-Capped Binary `HVG-SkillGate` (`S20b` / `S21b` / `S27` / `S28b`)

| Benchmark | Frozen Backbone | Purity | Static | Global | Flat Skills | **HVG-SkillGate** | $\Delta$ BA vs Global | $\Delta$ FPR vs Global |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Audio Full-Duplex | `Llama3.1-TPC2` | 91.0% | 80.03 / 8.1 | 81.21 / 10.9 | 81.56 / 9.5 | **82.01 / 9.8** | **+0.80** | **−1.05** |
| Medical 4-Dept | `MedSigLIP+CLIP` | 99.4% | 77.42 / 16.4 | 78.04 / 14.3 | 81.29 / 12.6 | **80.66 / 12.9** | **+2.62** | **−1.42** |
| Agent-SafetyBench | `Qwen2.5-7B` | 48.4% | 66.94 / 18.2 | 70.83 / 16.0 | 69.05 / 18.9 | **71.50 / 16.5** | **+0.67** | +0.53 |
| Agent-SafetyBench | `Qwen3-8B` | 53.9% | 66.18 / 16.4 | 72.20 / 14.1 | 70.79 / 16.3 | **73.31 / 14.5** | **+1.11** | +0.39 |
| AgentDojo (4-App) | `Qwen2.5-7B` | 84.9% | 71.40 / 26.4 | 79.67 / 17.3 | 76.39 / 19.8 | **80.30 / 16.6** | **+0.63** | **−0.69** |
| AgentDojo (4-App) | `Llama-3.1-8B` | 78.6% | 70.99 / 19.1 | 75.66 / 17.6 | 73.46 / 17.7 | **75.89 / 16.7** | +0.24 | **−0.84** |

Complete machine-verified metrics and pre-registered sprint conjunction pass/fail disclosures (`S20b`–`S40`) are bundled in [`runs/verified_summary_s01_s40.json`](runs/verified_summary_s01_s40.json).

## Quickstart

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m hvg_skill_gate.phase_theory
```

### Drop-In Python Usage (`TriStackSkillBank` for $K \ge 2$)

```python
import numpy as np
from hvg_skill_gate import TriStackConfig, TriStackSkillBank

mu, sd, rms = TriStackSkillBank.fit_warmup_stats(X_warmup)
bank = TriStackSkillBank(
    dim=1536,
    config=TriStackConfig(num_classes=8),  # works identically for K=2 or K>2
    mu=mu,
    sd=sd,
    warmup_rms=rms,
)

for x_t, z0_t, y_true in stream:
    dec = bank.predict(x_t, z0_t)                         # strictly causal
    bank.observe_feedback(x_t, z0_t, y_true, dec.slot_id) # 0 extra embedding bytes
```

### Drop-In Python Usage (`HierarchicalSkillGate` for FPR-Capped Binary Gates)

```python
from hvg_skill_gate import GateConfig, HierarchicalSkillGate

gate = HierarchicalSkillGate(dim=1536, config=GateConfig(target_fpr=0.10, guard_fpr=0.12))
for x_t, z0_t, y_true in stream:
    decision = gate.predict(x_t, z0_t)
    gate.observe_feedback(x_t, z0_t, y_true, decision.slot_id)
```

## Repository Structure

```text
hvg-skillgate/
├── hvg_skill_gate/         # Standalone zero-extra-storage Python package
│   ├── tristack.py         # Unified K >= 2 Zero-Hyperparam 3-Way Proper Convex LOO Stacking
│   ├── gate.py             # Safety-capped binary HierarchicalSkillGate (S20b parity)
│   └── phase_theory.py     # Explanatory conditional ridge excess-risk model (Proposition 1)
├── tests/                  # 12 unit & audit regression tests (LOO parity, KKT, causality, 0 extra bytes)
├── experiments/            # Sanitized reproducible evaluation scripts (S16b–S40)
├── runs/                   # Compact verified provenance summary JSON & conjunction disclosure
├── demo/                   # Interactive Full-Duplex Speech Replay & Skill Bank Console
├── paper/                  # LaTeX manuscript v4.0 (main.tex, references.bib)
└── figures/                # High-resolution 300-DPI paper figures
```

## Citation

```bibtex
@misc{hvgskillgate2026,
  title  = {When to Share and When to Specialize: Validation-Gated Residual Learning for Frozen Foundation Models},
  author = {Yan, Jiacheng},
  year   = {2026},
  url    = {https://github.com/innova-1/hvg-skillgate}
}
```
