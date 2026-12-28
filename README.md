# HVG-SkillGate: When to Share and When to Specialize

[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](pyproject.toml)

Official implementation of **When to Share and When to Specialize: Validation-Gated Residual Learning for Frozen Foundation Models** (*HVG-SkillGate*).

<p align="center">
  <img src="figures/fig_phase_transition_2d.png" width="95%" alt="Empirical 8-Benchmark Geometry and Controlled 5x5 Phase Transition"/>
</p>

## Overview

Adapting frozen foundation models online from streaming binary feedback (multi-department clinical triage, multi-step agent safety auditing, full-duplex speech turn-taking) faces a fundamental **share-versus-specialize dilemma**:
- **Single Global Continual Head (`Global`)** shares supervision across regimes, but suffers cross-regime boundary conflict (e.g., breast ultrasound vs. retinal fundus cosine `−0.202`).
- **Isolated Flat Skills (`Flat Skills`)** resolve orthogonal boundary conflict, yet suffer severe negative transfer (`−1.41` to `−3.29 pp`) across all four agent safety benchmarks where regimes share underlying safety semantics (cosine up to `+0.428`).

**HVG-SkillGate** attaches lightweight ($4.6\text{--}16.4\,\text{KB}$ per skill, $43\text{--}129\,\mu\text{s}$ routing, **zero extra replay feature storage**) validation-gated hierarchical residual heads ($w_k = w_{\text{glob}} + \Delta w_k$) to any frozen foundation model:
1. **Unsupervised Contextual Prototype Routing** (no domain IDs required).
2. **Single-Copy Shared Replay Store** (`0` additional feature bytes per slot vs. capacity-matched global replay).
3. **Exact Representer/Cholesky Row-Space Consolidation** ($11\text{--}72\,\text{ms}$ on CPU even at $d=4096$, primal--dual error $2.73 \times 10^{-12}$).
4. **Chronological 65/35 Shadow Validation & Bounded Empirical Risk Gating** with seamless dynamic fallback to live $w_{\text{glob}}$.

## Key Results

| Benchmark | Frozen Backbone | Purity | Static | Global | Flat Skills | **HVG-SkillGate** | $\Delta$ BA vs Global | $\Delta$ FPR vs Global |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Audio Full-Duplex | `Llama3.1-TPC2` | 91.0% | 80.03 / 8.1 | 81.21 / 10.9 | 81.56 / 9.5 | **82.01 / 9.8** | **+0.80** | **−1.05** |
| Medical 4-Dept | `MedSigLIP+CLIP` | 99.4% | 77.42 / 16.4 | 78.04 / 14.3 | 81.29 / 12.6 | **80.66 / 12.9** | **+2.62** | **−1.42** |
| Agent-SafetyBench | `Qwen2.5-7B` | 48.4% | 66.94 / 18.2 | 70.83 / 16.0 | 69.05 / 18.9 | **71.50 / 16.5** | **+0.67** | +0.53 |
| Agent-SafetyBench | `Qwen3-8B` | 53.9% | 66.18 / 16.4 | 72.20 / 14.1 | 70.79 / 16.3 | **73.31 / 14.5** | **+1.11** | +0.39 |
| AgentDojo (4-App) | `Qwen2.5-7B` | 84.9% | 71.40 / 26.4 | 79.67 / 17.3 | 76.39 / 19.8 | **80.30 / 16.6** | **+0.63** | **−0.69** |
| AgentDojo (4-App) | `Llama-3.1-8B` | 78.6% | 70.99 / 19.1 | 75.66 / 17.6 | 73.46 / 17.7 | **75.89 / 16.7** | +0.24 | **−0.84** |

- **Open-World Unseen-Department Cold-Start (4-Fold Medical LODO):** `+17.61 pp` Day-2 BA over Static (`+7.40 pp [+5.64, +9.22]` over matched Global), improving `12/12` known-department cells relative to Global.
- **Controlled 5×5 Phase Transition:** `84%` sign agreement with our explanatory conditional ridge model; cuts worst-case regret by **60.5%** vs. Global (`2.52` vs. `6.37 pp`) and **42.2%** vs. Flat (`4.35 pp`).
- **Live Full-Duplex Deployment Anchor (173 replays):** `4 KB` frozen-hidden causal gate raises timely role-switching from `0%` to `82.3%` while cutting backchannel/background false interventions from `>94%` (VAD) to `<8%`.

## Quickstart

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m hvg_skill_gate.phase_theory
```

### Drop-In Python Usage (Any Frozen Foundation Model)

```python
import numpy as np
from hvg_skill_gate import GateConfig, HierarchicalSkillGate

gate = HierarchicalSkillGate(dim=1536, config=GateConfig(target_fpr=0.10, guard_fpr=0.12))

# Online streaming loop
for x_t, z0_t, y_true in stream:
    decision = gate.predict(x_t, z0_t)          # strictly causal, ~43–129 us
    events = gate.observe_feedback(             # 0 extra embedding bytes per slot
        x_t, z0_t, y_true, decision.slot_id
    )
```

## Repository Structure

```text
hvg-skillgate/
├── hvg_skill_gate/         # Standalone zero-extra-storage Python package & ridge phase theory
│   ├── gate.py             # HierarchicalSkillGate (Representer/Cholesky + 65/35 shadow gate)
│   └── phase_theory.py     # Explanatory conditional ridge excess-risk model (Proposition 1)
├── tests/                  # Causality, purity invariance, and zero-extra-storage unit tests
├── experiments/            # Reproducible evaluation scripts (4 benchmarks x 4 backbones, LORO, S29/S30)
├── demo/                   # Interactive Full-Duplex Speech Replay & Live Server Console
├── paper/                  # LaTeX manuscript (main.tex, references.bib, 300-DPI figures)
└── figures/                # High-resolution paper figures
```

## Interactive Full-Duplex Demo

See [`demo/README.md`](demo/README.md) to launch the 3-tab browser console supporting 173 full-duplex speech replays, offline 4-scenario skill-bank simulation, and live server-connected LLM interruption & online feedback adaptation.

## Citation

```bibtex
@misc{hvgskillgate2026,
  title  = {When to Share and When to Specialize: Validation-Gated Residual Learning for Frozen Foundation Models},
  author = {Yan, Jiacheng},
  year   = {2026},
  url    = {https://github.com/innova-1/hvg-skillgate}
}
```
