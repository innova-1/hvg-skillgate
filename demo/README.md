# Full-Duplex Decision Gate & Continual Skill Bank Interactive Console

## Quick Launch (CPU-Only / Zero External Web Frameworks)

Run from the repository root:
```bash
python -B -X utf8 demo/server.py --port 8765 --open
```

The browser opens `http://127.0.0.1:8765`.

> **Public Clone Fallback**: In a fresh clone without optional private audio replay logs (`av.jsonl`, `deploy_*.jsonl`, `runs/S07b-gpu-finish-early83/`), Tab 2 (Self-Evolving Skill Bank Sandbox) automatically falls back to a built-in deterministic 4-scenario synthetic stream so you can test routing, slot spawning, manual feedback on the currently staged utterance, and online adaptation immediately.

## Modules

1. **Tab 1 — Full-Duplex 173/173 Replay Studio** *(requires local AV-DuplexBench replay logs)*
   - Inspects all 173 real `AV-DuplexBench` streaming replays (81 true interruptions / 49 backchannels / 43 background speech) with 160 ms frame-by-frame `Joint Gate (4 KB)` vs. `Acoustic` vs. `VAD` waveforms and blind answer grades (`S13` / `S22`).
2. **Tab 2 — Online Self-Evolving Skill Bank Sandbox (`HVG-SkillGate`)**
   - Runs [`hvg_skill_gate/gate.py`](../hvg_skill_gate/gate.py) live (single-copy shared replay store, `0` extra slot embedding bytes, Representer/Cholesky row-space consolidation, bounded conformal calibration, chronological 65/35 shadow guard).
   - Supports 4-scenario switching, Day-1 → Day-2 automated replay, and manual feedback (`y=1` / `y=0`) applied directly to the currently staged utterance.
3. **Tab 3 — Live Server-Connected Interactive Duplex Console**
   - Connects to [`demo/remote_live_engine.py`](remote_live_engine.py) with idempotent `session_id` + `turn_id` feedback deduplication.

## Drop-In Python Usage (Binary `HVG-SkillGate` & Multi-Class `TriStackSkillBank`)

### 1. Zero-Hyperparameter Unified $K \ge 2$ (`TriStackSkillBank`)
```python
import numpy as np
from hvg_skill_gate import TriStackConfig, TriStackSkillBank

mu, sd, rms = TriStackSkillBank.fit_warmup_stats(X_warmup)
bank = TriStackSkillBank(dim=1536, config=TriStackConfig(num_classes=8), mu=mu, sd=sd, warmup_rms=rms)

dec = bank.predict(x_t, z0_logits_K)  # strictly causal; works for K=2 or K>2
bank.observe_feedback(x_t, z0_logits_K, y_true_class, dec.slot_id)
```

### 2. Safety-Capped Binary Gate (`HierarchicalSkillGate`)
```python
from hvg_skill_gate import GateConfig, HierarchicalSkillGate

gate = HierarchicalSkillGate(dim=4096, config=GateConfig(target_fpr=0.10, guard_fpr=0.12))
dec = gate.predict(hidden_state_tensor, z0=static_head_logit)
events = gate.observe_feedback(hidden_state_tensor, z0=static_head_logit, y=y, slot_id=dec.slot_id)
```
