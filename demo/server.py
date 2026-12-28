"""Interactive Full-Duplex Decision Gate & Self-Evolving Skill Bank Web Server.

Zero external web dependencies (Python stdlib http.server + NumPy/SciPy).
Serves:
  - Tab 1: Live 173/173 AV-DuplexBench Full-Duplex Replay Studio (real S07b ticks + replays + S13/S22 grades)
  - Tab 2: Live Self-Evolving G2_hier_safe_clipped Skill Bank Sandbox over real 4-scenario audio streams

Run:
  python -B -X utf8 demo/server.py --port 8765
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import subprocess
import sys
import tempfile
import threading
import wave
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
import urllib.request
import urllib.error

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
ROOT = DEMO_DIR.parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from hvg_skill_gate import GateConfig, HierarchicalSkillGate

TASK_NAMES = {
    1: ("true_interruption", "真打断 True Interruption"),
    2: ("backchannel", "附和 Backchannel"),
    3: ("background_speech", "背景人声 Background Speech"),
}
SCENE_LABELS = {
    "av_early": "AV-DuplexBench 英文视频对话",
    "sw_clean": "Switchboard 英文干净对话",
    "sw_history": "Switchboard 多轮历史漂移",
    "zh_clean": "中文全双工对话 (ZH Clean)",
}
DEPLOY_THRESHOLD = 1.651  # Frozen deploy joint threshold used across S02-S20b


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def load_replay_studio_data() -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Load all 173 verified live replays, ticks, Q1/Q2 metadata, and S13/S22 blind grades.
    Returns empty lists if optional private replay logs are not present in a public clone.
    """
    if not (ROOT / "av.jsonl").exists() or not (ROOT / "runs/S07b-gpu-finish-early83/merged_early_173_replay.jsonl").exists():
        return [], {}
    av_meta: Dict[str, Dict[str, Any]] = {}
    with (ROOT / "av.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            av_meta[r["id"]] = r

    # Load S13 and S22 blind grades keyed by exact bkey(id, text) and (q2, text)
    s13_by_bkey: Dict[str, str] = {}
    s22_by_text: Dict[Tuple[str, str], Dict[str, str]] = {}
    q_path = ROOT / "runs/S13-blind-grade-173/blind_queue.jsonl"
    s13_grades_path = ROOT / "runs/S13-blind-grade-173/grades.json"
    s22_grades_path = ROOT / "runs/S22-multijudge-blind-audit/grades_3judges.jsonl"
    queue_by_idx: Dict[int, Dict[str, Any]] = {}
    if q_path.exists():
        with q_path.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                queue_by_idx[int(r["idx"])] = r
    if s13_grades_path.exists():
        raw_g = json.loads(s13_grades_path.read_text(encoding="utf-8"))
        if isinstance(raw_g, dict):
            s13_by_bkey = {str(k): str(v) for k, v in raw_g.items()}
    if s22_grades_path.exists():
        with s22_grades_path.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                q = queue_by_idx.get(int(r["idx"]))
                if q:
                    j1 = str(r.get("Qwen2.5-7B-Instruct", ""))
                    j2 = str(r.get("Meta-Llama-3.1-8B-Instruct", ""))
                    j3 = str(r.get("Qwen3-8B", ""))
                    maj_s = sum(v == "S" for v in (j1, j2, j3)) >= 2
                    s22_by_text[(q["q2"], q["text"])] = {
                        "qwen25": j1,
                        "llama31": j2,
                        "qwen3": j3,
                        "majority": "True" if maj_s else "False",
                    }

    ticks_by_id: Dict[str, Dict[str, Any]] = {}
    with (ROOT / "runs/S07b-gpu-finish-early83/merged_early_173_ticks.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ticks_by_id[r["id"]] = r

    cases_index: List[Dict[str, Any]] = []
    cases_detail: Dict[str, Dict[str, Any]] = {}

    with (ROOT / "runs/S07b-gpu-finish-early83/merged_early_173_replay.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cid = r["id"]
            meta = av_meta.get(cid, {})
            task_id = int(meta.get("task", 1))
            task_code, task_zh = TASK_NAMES.get(task_id, ("unknown", "未知"))
            q1_raw = str(meta.get("q1", ""))
            q2_raw = str(meta.get("q2", ""))
            # Strip leading "[25.0s] " timestamps cleanly for display & matching
            q1_clean = q1_raw.split("] ", 1)[1] if q1_raw.startswith("[") and "] " in q1_raw else q1_raw
            q2_clean = q2_raw.split("] ", 1)[1] if q2_raw.startswith("[") and "] " in q2_raw else q2_raw

            arms_map: Dict[str, Dict[str, Any]] = {}
            t1, t2, t3 = 6.4, 8.48, 10.08
            for arm_obj in r.get("arms", []):
                aname = arm_obj["arm"]
                t1 = _safe_float(arm_obj.get("t1"), t1)
                t2 = _safe_float(arm_obj.get("t2"), t2)
                t3 = _safe_float(arm_obj.get("t3"), t3)
                turns = arm_obj.get("turns", [])
                stops = arm_obj.get("stops", [])
                turn1 = turns[0] if len(turns) >= 1 else None
                turn2 = turns[1] if len(turns) >= 2 else None
                turn2_text = turn2["text"] if turn2 else ""
                bk = hashlib.sha256(f"review27/tpc2/{cid}/{turn2_text}".encode("utf-8")).hexdigest()[:14] if turn2_text else ""
                s13_g = s13_by_bkey.get(bk, "") if bk else ""
                s22_g = s22_by_text.get((q2_clean, turn2_text), {}) if turn2_text else {}

                # Check if forced stop occurred
                forced_stop_t = None
                for st in stops:
                    if st.get("stop") != st.get("native_next") or st.get("forced") or st.get("reason"):
                        forced_stop_t = _safe_float(st.get("t"))
                        break
                first_stop_t = _safe_float(stops[0]["t"]) if stops else None
                arms_map[aname] = {
                    "arm": aname,
                    "t1": t1,
                    "t2": t2,
                    "t3": t3,
                    "start": _safe_float(arm_obj.get("start")),
                    "first_stop_t": first_stop_t,
                    "forced_stop_t": forced_stop_t,
                    "n_turns": len(turns),
                    "turn1": turn1,
                    "turn2": turn2,
                    "s13_grade": s13_g,
                    "s22_grades": s22_g,
                }

            tk = ticks_by_id.get(cid, {})
            n_steps = int(tk.get("n_steps", tk.get("n", len(tk.get("joint", [])))))
            st0 = _safe_float(tk.get("start"), t1)
            now_arr = [round(st0 + 0.16 * i, 3) for i in range(n_steps)]
            energy_arr = [round(_safe_float(v), 2) for v in tk.get("energy", [])]
            active_arr = [int(bool(v)) for v in tk.get("active", [])]
            acoustic_arr = [round(_safe_float(v), 3) for v in tk.get("acoustic", [])]
            shared_arr = [round(_safe_float(v), 3) for v in tk.get("shared", [])]
            joint_arr = [round(_safe_float(v), 3) for v in tk.get("joint", [])]
            us_arr = [round(_safe_float(v), 1) for v in tk.get("us", [])]
            median_us = float(np.median(us_arr[1:])) if len(us_arr) > 2 else (us_arr[0] if us_arr else 340.0)

            # Determine active eligibility & highlight tags for defense showcase
            nat = arms_map.get("natural", {})
            jnt = arms_map.get("joint", {})
            vad = arms_map.get("vad", {})
            nat_t1_end = _safe_float((nat.get("turn1") or {}).get("end"), 0.0)
            active_eligible = nat_t1_end >= t2 - 0.05

            highlight = ""
            if active_eligible and task_id == 1:
                if jnt.get("s13_grade") == "S" and nat.get("n_turns", 0) < 2 and jnt.get("n_turns", 0) >= 2:
                    highlight = "showcase_true_int"
            elif active_eligible and task_id == 2:
                jnt_forced = jnt.get("forced_stop_t") is not None
                vad_forced = vad.get("forced_stop_t") is not None
                if (not jnt_forced) and vad_forced:
                    highlight = "showcase_backchannel"
            elif active_eligible and task_id == 3:
                jnt_forced = jnt.get("forced_stop_t") is not None
                vad_forced = vad.get("forced_stop_t") is not None
                if (not jnt_forced) and vad_forced:
                    highlight = "showcase_background"

            summary_item = {
                "id": cid,
                "task_id": task_id,
                "task_code": task_code,
                "task_zh": task_zh,
                "source": str(meta.get("source", "")),
                "q1": q1_clean,
                "q2": q2_clean,
                "t2": round(t2, 2),
                "t3": round(t3, 2),
                "active_eligible": active_eligible,
                "joint_turns": jnt.get("n_turns", 0),
                "natural_turns": nat.get("n_turns", 0),
                "joint_s13": jnt.get("s13_grade", ""),
                "median_us": round(median_us, 1),
                "highlight": highlight,
            }
            cases_index.append(summary_item)
            cases_detail[cid] = {
                **summary_item,
                "t1": round(t1, 2),
                "ticks": {
                    "t": now_arr,
                    "energy": energy_arr,
                    "active": active_arr,
                    "acoustic": acoustic_arr,
                    "shared": shared_arr,
                    "joint": joint_arr,
                    "us": us_arr,
                },
                "arms": {k: arms_map[k] for k in ("natural", "vad", "acoustic", "delay16", "joint", "shared", "cautious", "eager", "immediate") if k in arms_map},
            }

    # Sort showcases first so the user immediately sees the cleanest defense examples
    priority = {"showcase_true_int": 0, "showcase_backchannel": 1, "showcase_background": 2, "": 3}
    cases_index.sort(key=lambda x: (priority.get(x["highlight"], 3), x["task_id"], x["id"]))
    return cases_index, cases_detail


class LiveSkillSandbox:
    """Real-time interactive sandbox running HierarchicalSkillGate vs G0_static vs G1_global_matched
    on the 4 real audio deployment streams (av_early, sw_clean, sw_history, zh_clean)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.scenes: Dict[str, List[Dict[str, Any]]] = self._load_real_streams()
        # Fit unsupervised standardization stats on AV + SW_clean warmup slice (strictly causal)
        warm_feats = np.stack(
            [r["feat"] for s in ("av_early", "sw_clean") for r in self.scenes[s][:40]],
            axis=0,
        )
        self.scaler_mean = warm_feats.mean(axis=0)
        self.scaler_std = np.maximum(warm_feats.std(axis=0), 1e-4)
        self.dim = int(warm_feats.shape[1])
        self.reset()

    def _load_real_streams(self) -> Dict[str, List[Dict[str, Any]]]:
        labels: Dict[str, int] = {}
        for fn in ("targets.jsonl", "sw_targets.jsonl"):
            p = ROOT / fn
            if not p.exists():
                continue
            with p.open(encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    labels[r["id"]] = 1 if r.get("positive") else 0

        files = {
            "av_early": "deploy_av_early.jsonl",
            "sw_clean": "deploy_sw_clean.jsonl",
            "sw_history": "deploy_sw_history.jsonl",
            "zh_clean": "deploy_zh_clean.jsonl",
        }
        out: Dict[str, List[Dict[str, Any]]] = {}
        missing_any = any(not (ROOT / fn).exists() for fn in files.values())
        if missing_any:
            # Built-in deterministic synthetic 4-scenario fallback so public GitHub clones run out-of-the-box
            rng_np = np.random.default_rng(1227)
            centers = {
                "av_early": np.array([1.8, 1.2, 0.4, 1.5, 1.0, 0.2, 0.1, 0.0, 0.3, 0.2, 0.1, 0.4, 0.8, 0.0, 0.0, 0.5]),
                "sw_clean": np.array([-1.4, -0.8, 0.5, -1.1, -0.7, 1.2, 0.9, 0.6, 0.6, 0.4, 0.3, 0.5, 0.7, 0.2, 0.1, 0.4]),
                "sw_history": np.array([0.2, 0.1, 0.9, -0.4, -0.3, -1.4, -1.0, -0.7, 1.4, 1.1, 0.8, 0.9, 0.6, 1.2, 1.0, 0.8]),
                "zh_clean": np.array([0.4, 0.3, 0.3, 1.6, 1.2, 1.1, 0.8, 0.5, -1.2, -0.9, -0.6, 0.3, 0.9, -0.5, -0.4, 0.6]),
            }
            for sc, cen in centers.items():
                rows = []
                w_sc = rng_np.normal(scale=0.6, size=16)
                for idx in range(120):
                    y = int(idx % 2)
                    feat = cen + (0.9 if y else -0.9) * w_sc + rng_np.normal(scale=0.55, size=16)
                    z0 = float(0.6 * (1 if y else -1) + rng_np.normal(scale=0.8))
                    rows.append({
                        "id": f"synth_{sc}_{idx:03d}",
                        "scene": sc,
                        "y": y,
                        "z0": z0,
                        "feat": feat,
                        "joint_peak": round(z0 + DEPLOY_THRESHOLD, 3),
                        "acoustic_peak": round(float(feat[5]), 3),
                        "energy_peak": round(float(feat[8]), 1),
                    })
                out[sc] = rows
            return out
        for scene, fn in files.items():
            rows: List[Dict[str, Any]] = []
            with (ROOT / fn).open(encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    rid = r["id"]
                    if rid not in labels:
                        continue
                    t = np.asarray(r.get("t", []), dtype=np.float64)
                    jnt = np.asarray(r.get("joint", []), dtype=np.float64)
                    shd = np.asarray(r.get("shared", []), dtype=np.float64)
                    aco = np.asarray(r.get("acoustic", []), dtype=np.float64)
                    eng = np.asarray(r.get("energy", []), dtype=np.float64)
                    dur = np.asarray(r.get("duration", []), dtype=np.float64)
                    act = np.asarray(r.get("active", []), dtype=np.float64)
                    if len(t) < 3 or len(jnt) != len(t):
                        continue

                    # Causal decision window [0.0, 2.0]s after user speech onset
                    win = (t >= 0.0) & (t <= 2.0)
                    pre = t < 0.0
                    if not np.any(win):
                        win = np.ones_like(t, dtype=bool)
                    j_w, s_w, a_w, e_w = jnt[win], shd[win], aco[win], eng[win]
                    d_w, ac_w = dur[win], act[win]
                    j_pre = float(np.mean(jnt[pre])) if np.any(pre) else float(jnt[0])
                    s_pre = float(np.mean(shd[pre])) if np.any(pre) else float(shd[0])
                    a_pre = float(np.mean(aco[pre])) if np.any(pre) else float(aco[0])
                    e_pre = float(np.mean(eng[pre])) if np.any(pre) else float(eng[0])

                    peak_i = int(np.argmax(j_w))
                    z0 = float(j_w[peak_i] - DEPLOY_THRESHOLD)
                    # Purely observable 16-dim causal acoustic-semantic trajectory descriptor (ZERO scene ID!)
                    feat = np.array(
                        [
                            float(j_w[peak_i]),
                            float(np.mean(j_w)),
                            float(np.std(j_w)),
                            float(s_w[peak_i]),
                            float(np.mean(s_w)),
                            float(a_w[peak_i]),
                            float(np.mean(a_w)),
                            float(np.max(a_w) - a_pre),
                            float(np.max(e_w)),
                            float(np.mean(e_w)),
                            float(np.max(e_w) - e_pre),
                            float(np.max(d_w)),
                            float(np.mean(ac_w)),
                            float(j_pre),
                            float(s_pre),
                            float(len(t) / 40.0),
                        ],
                        dtype=np.float64,
                    )
                    rows.append(
                        {
                            "id": rid,
                            "scene": scene,
                            "y": labels[rid],
                            "z0": z0,
                            "feat": feat,
                            "joint_peak": round(float(j_w[peak_i]), 3),
                            "acoustic_peak": round(float(np.max(a_w)), 3),
                            "energy_peak": round(float(np.max(e_w)), 1),
                        }
                    )
            rng = random.Random(1227)
            rng.shuffle(rows)
            out[scene] = rows
        return out

    def reset(self) -> Dict[str, Any]:
        with self._lock:
            cfg = GateConfig(
                target_fpr=0.10,
                guard_fpr=0.12,
                lam_w=10.0,
                lam_b=0.5,
                n_min=24,
                min_class=6,
                slot_cap=400,
                k_max=6,
                cos_thresh=0.25,  # Exact S20b paper default
                milestones=(24, 39, 54),
                milestone_step=25,
            )
            self.gate = HierarchicalSkillGate(
                dim=self.dim,
                config=cfg,
                scaler_mean=self.scaler_mean,
                scaler_std=self.scaler_std,
            )
            # Also track matched-capacity G1_global_matched cleanly (k_max=1, cap=2400)
            cfg_g1 = GateConfig(
                target_fpr=0.10,
                guard_fpr=0.12,
                lam_w=10.0,
                lam_b=0.5,
                n_min=24,
                min_class=6,
                slot_cap=2400,
                k_max=1,
                cos_thresh=-1.0,
                milestones=(24, 39, 54),
                milestone_step=25,
            )
            self.g1 = HierarchicalSkillGate(
                dim=self.dim,
                config=cfg_g1,
                scaler_mean=self.scaler_mean,
                scaler_std=self.scaler_std,
            )
            self.cursors = {s: 0 for s in self.scenes}
            self.step_count = 0
            self.active_scene = "av_early"
            self.history: List[Dict[str, Any]] = []
            self.curve: List[Dict[str, Any]] = []
            self.counts = {
                m: {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
                for m in ("static", "global", "hier")
            }
            self.pending_sample: Optional[Dict[str, Any]] = None
            self.pending_decision: Optional[Dict[str, Any]] = None
            return self._snapshot()

    def _peek_pending(self, scene: str) -> Dict[str, Any]:
        """Stage and return the current pending utterance without advancing the cursor until feedback arrives."""
        if self.pending_sample is None or self.pending_sample.get("scene") != scene:
            pool = self.scenes[scene]
            idx = self.cursors[scene] % len(pool)
            self.pending_sample = pool[idx]
        return self.pending_sample

    def _next_item(self, scene: str, use_pending: bool = False) -> Dict[str, Any]:
        if use_pending and self.pending_sample is not None and self.pending_sample.get("scene") == scene:
            item = self.pending_sample
            self.pending_sample = None
            self.cursors[scene] += 1
            return item
        self.pending_sample = None
        pool = self.scenes[scene]
        idx = self.cursors[scene] % len(pool)
        self.cursors[scene] += 1
        return pool[idx]

    def _record_outcome(self, method: str, pred: bool, y: int) -> None:
        c = self.counts[method]
        if y == 1 and pred:
            c["tp"] += 1
        elif y == 1 and not pred:
            c["fn"] += 1
        elif y == 0 and pred:
            c["fp"] += 1
        else:
            c["tn"] += 1

    def _metrics_from_counts(self, c: Dict[str, int]) -> Dict[str, float]:
        p = c["tp"] + c["fn"]
        n = c["tn"] + c["fp"]
        tpr = c["tp"] / p if p > 0 else 0.0
        fpr = c["fp"] / n if n > 0 else 0.0
        ba = 0.5 * (tpr + (1.0 - fpr)) if (p > 0 and n > 0) else (tpr if p > 0 else 1.0 - fpr)
        return {
            "ba": round(ba * 100.0, 2),
            "tpr": round(tpr * 100.0, 2),
            "fpr": round(fpr * 100.0, 2),
        }

    def step_batch(self, scene: str, count: int = 10, override_y: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            if scene == "auto_day1_day2":
                # Simulate a full 2-day 4-scenario deployment stream cleanly in ~280 utterances
                plan = [
                    ("av_early", 35),
                    ("sw_clean", 35),
                    ("sw_history", 35),
                    ("zh_clean", 45),
                    ("av_early", 35),
                    ("sw_clean", 35),
                    ("sw_history", 35),
                    ("zh_clean", 45),
                ]
                for sc, n_sc in plan:
                    self._run_items(sc, n_sc, None)
            else:
                if scene not in self.scenes:
                    scene = "av_early"
                self.active_scene = scene
                self._run_items(scene, max(1, min(200, int(count))), override_y)
            return self._snapshot()

    def _run_items(self, scene: str, count: int, override_y: Optional[int]) -> None:
        self.active_scene = scene
        for _ in range(count):
            # When manual feedback arrives (override_y is not None, count == 1), apply it to the
            # currently displayed pending utterance instead of skipping to a new unseen utterance.
            item = self._next_item(scene, use_pending=(override_y is not None and count == 1))
            x = item["feat"]
            z0 = item["z0"]
            y = int(override_y) if (override_y is not None and count == 1) else int(item["y"])

            # Strictly causal predictions BEFORE feedback
            pred_static = bool(z0 > 0.0)
            dec_g1 = self.g1.predict(x, z0)
            dec_hier = self.gate.predict(x, z0)

            self._record_outcome("static", pred_static, y)
            self._record_outcome("global", dec_g1.trigger, y)
            self._record_outcome("hier", dec_hier.trigger, y)

            # Observe feedback AFTER prediction
            self.g1.observe_feedback(x, z0, y, dec_g1.slot_id, scene_tag=scene)
            events = self.gate.observe_feedback(x, z0, y, dec_hier.slot_id, scene_tag=scene)
            self.step_count += 1

            self.history.append(
                {
                    "step": self.step_count,
                    "id": item["id"],
                    "scene": scene,
                    "y": y,
                    "static_pred": int(pred_static),
                    "hier_pred": int(dec_hier.trigger),
                    "hier_score": round(dec_hier.score, 3),
                    "slot_id": dec_hier.slot_id,
                    "cos_sim": round(dec_hier.cos_sim, 3),
                    "spawned": dec_hier.spawned_new_slot,
                    "used_specialist": dec_hier.used_specialist,
                    "route_us": round(dec_hier.route_us, 1),
                    "events": [f"{e.scope}[{e.slot_id}]:{e.reason}({e.elapsed_ms:.1f}ms)" for e in events],
                }
            )
            if len(self.history) > 40:
                self.history = self.history[-40:]

            if self.step_count % 5 == 0 or count == 1:
                self.curve.append(
                    {
                        "step": self.step_count,
                        "scene": scene,
                        "static_ba": self._metrics_from_counts(self.counts["static"])["ba"],
                        "global_ba": self._metrics_from_counts(self.counts["global"])["ba"],
                        "hier_ba": self._metrics_from_counts(self.counts["hier"])["ba"],
                        "static_fpr": self._metrics_from_counts(self.counts["static"])["fpr"],
                        "global_fpr": self._metrics_from_counts(self.counts["global"])["fpr"],
                        "hier_fpr": self._metrics_from_counts(self.counts["hier"])["fpr"],
                    }
                )
                if len(self.curve) > 250:
                    self.curve = self.curve[-250:]

    def _snapshot(self) -> Dict[str, Any]:
        pending = self._peek_pending(self.active_scene)
        return {
            "step_count": self.step_count,
            "active_scene": self.active_scene,
            "scene_labels": SCENE_LABELS,
            "pending_item": {
                "id": pending["id"],
                "scene": pending["scene"],
                "z0": round(float(pending["z0"]), 3),
                "joint_peak": pending.get("joint_peak"),
                "acoustic_peak": pending.get("acoustic_peak"),
            },
            "metrics": {m: self._metrics_from_counts(c) for m, c in self.counts.items()},
            "gate_state": self.gate.export_state(),
            "curve": self.curve,
            "recent_steps": self.history[-15:],
        }


AUDIO_CACHE_DIR = DEMO_DIR / ".audio_cache"
AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
_AUDIO_LOCK = threading.Lock()


def _synth_sapi_wavs(items: List[Tuple[str, str, Path]]) -> None:
    """Synthesize multiple (voice_hint, text, out_wav_path) in one fast Windows SAPI PowerShell call."""
    if not items:
        return
    # Escape cleanly via a temporary JSON spec passed to PowerShell
    spec = [{"voice": v, "text": t[:420], "path": str(p)} for v, t, p in items]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(spec, tf, ensure_ascii=False)
        spec_path = tf.name
    ps_script = f"""
Add-Type -AssemblyName System.Speech
$items = Get-Content -Raw -Encoding UTF8 '{spec_path}' | ConvertFrom-Json
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = $synth.GetInstalledVoices() | ForEach-Object {{ $_.VoiceInfo.Name }}
foreach ($it in $items) {{
    $target = $voices | Where-Object {{ $_ -like ('*' + $it.voice + '*') }} | Select-Object -First 1
    if ($target) {{ $synth.SelectVoice($target) }}
    $synth.Rate = 1
    $synth.SetOutputToWaveFile($it.path)
    $synth.Speak($it.text)
    $synth.SetOutputToNull()
}}
$synth.Dispose()
"""
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            check=True,
            capture_output=True,
            text=True,
            timeout=25,
        )
    finally:
        try:
            Path(spec_path).unlink(missing_ok=True)
        except Exception:
            pass


def _read_wav_mono_float(path: Path, target_sr: int = 22050) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    if sr != target_sr and len(arr) > 1:
        new_len = max(1, int(round(len(arr) * target_sr / sr)))
        arr = np.interp(
            np.linspace(0, len(arr) - 1, new_len),
            np.arange(len(arr)),
            arr,
        ).astype(np.float32)
    return arr


def _make_chime(freq1: float, freq2: float, dur_s: float = 0.14, sr: int = 22050, amp: float = 0.22) -> np.ndarray:
    n = int(dur_s * sr)
    t = np.linspace(0.0, dur_s, n, endpoint=False)
    half = n // 2
    sig = np.zeros(n, dtype=np.float32)
    sig[:half] = np.sin(2.0 * np.pi * freq1 * t[:half])
    sig[half:] = np.sin(2.0 * np.pi * freq2 * t[half:])
    env = np.minimum(1.0, np.linspace(0, 12, n)) * np.exp(-4.5 * t / max(dur_s, 1e-3))
    return (sig * env * amp).astype(np.float32)


def render_duplex_mix_wav(case_detail: Dict[str, Any], arm_name: str) -> Tuple[bytes, float, float]:
    """Render a timeline-synchronized real full-duplex overlapping WAV for (case_id, arm_name).
    Returns (wav_bytes, timeline_t0, timeline_t_end) so the UI playhead syncs 1:1 with real time!
    """
    cid = case_detail["id"]
    arm = case_detail["arms"].get(arm_name) or case_detail["arms"].get("joint")
    ticks_t = case_detail["ticks"].get("t") or [0.0, 12.0]
    t0 = float(ticks_t[0])
    t_end_ticks = float(ticks_t[-1])

    cache_key = hashlib.sha256(f"v2|{cid}|{arm_name}|{t0:.3f}|{t_end_ticks:.3f}".encode()).hexdigest()[:16]
    cache_wav = AUDIO_CACHE_DIR / f"{cid}_{arm_name}_{cache_key}.wav"
    cache_meta = AUDIO_CACHE_DIR / f"{cid}_{arm_name}_{cache_key}.json"
    if cache_wav.exists() and cache_meta.exists():
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        return cache_wav.read_bytes(), float(meta["t0"]), float(meta["t_end"])

    sr = 22050
    turn1 = arm.get("turn1") or {}
    turn2 = arm.get("turn2") or {}
    t1_text = str(turn1.get("text") or "").strip()
    t2_text = str(turn2.get("text") or "").strip()
    q2_text = str(case_detail.get("q2") or "").strip()

    with _AUDIO_LOCK:
        if cache_wav.exists() and cache_meta.exists():
            meta = json.loads(cache_meta.read_text(encoding="utf-8"))
            return cache_wav.read_bytes(), float(meta["t0"]), float(meta["t_end"])

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            to_synth: List[Tuple[str, str, Path]] = []
            p_t1, p_q2, p_t2 = tdp / "t1.wav", tdp / "q2.wav", tdp / "t2.wav"
            if t1_text:
                to_synth.append(("Zira", t1_text, p_t1))
            if q2_text:
                to_synth.append(("David", q2_text, p_q2))
            if t2_text:
                to_synth.append(("Zira", t2_text, p_t2))
            _synth_sapi_wavs(to_synth)

            w_t1 = _read_wav_mono_float(p_t1, sr) if p_t1.exists() else np.zeros(0, dtype=np.float32)
            w_q2 = _read_wav_mono_float(p_q2, sr) if p_q2.exists() else np.zeros(0, dtype=np.float32)
            w_t2 = _read_wav_mono_float(p_t2, sr) if p_t2.exists() else np.zeros(0, dtype=np.float32)

        t1_start = float(turn1.get("start", t0))
        t1_end = float(turn1.get("end", t_end_ticks))
        q2_start = float(case_detail.get("t2", t0 + 2.0))
        forced_stop = arm.get("forced_stop_t")
        t2_start = float(turn2.get("start", (forced_stop or q2_start) + 1.2)) if t2_text else None

        # Trim Turn-1 audio strictly at real stop/end timestamp (real full-duplex barge-in cut!)
        if len(w_t1) > 0:
            cut_t = float(forced_stop) if forced_stop is not None else t1_end
            max_dur = max(0.25, cut_t - t1_start)
            max_samples = min(len(w_t1), int(max_dur * sr))
            w_t1 = w_t1[:max_samples].copy()
            # Smooth 25ms fade-out so barge-in cut sounds crisp without harsh DC pop
            fade = min(len(w_t1), int(0.025 * sr))
            if fade > 0:
                w_t1[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

        # Ensure Turn-2 starts cleanly after Q2 or at real turn2.start
        if t2_start is not None and len(w_t2) > 0:
            t2_end_est = t2_start + len(w_t2) / sr
        else:
            t2_end_est = t_end_ticks
        q2_end_est = q2_start + len(w_q2) / sr
        t_end = max(t_end_ticks, q2_end_est + 0.3, t2_end_est + 0.3)
        total_samples = max(sr, int(math.ceil((t_end - t0) * sr)))
        mix = np.zeros(total_samples, dtype=np.float32)

        def add_at(sig: np.ndarray, abs_t: float, gain: float = 0.85) -> None:
            if len(sig) == 0:
                return
            idx = max(0, int(round((abs_t - t0) * sr)))
            end = min(total_samples, idx + len(sig))
            if end > idx:
                mix[idx:end] += gain * sig[: end - idx]

        add_at(w_t1, t1_start, gain=0.80)
        add_at(w_q2, q2_start, gain=0.95)
        if forced_stop is not None:
            # Crisp chime on true interruption stop, low warning buzz on false interrupt!
            is_true_int = int(case_detail.get("task_id", 1)) == 1
            chime = _make_chime(880.0, 1320.0, 0.14, sr, 0.24) if is_true_int else _make_chime(320.0, 220.0, 0.18, sr, 0.28)
            add_at(chime, float(forced_stop), gain=1.0)
        elif int(case_detail.get("task_id", 1)) != 1 and arm_name in ("joint", "shared"):
            # Subtle green hold-floor confirmation ping when successfully resisting backchannel/bg
            add_at(_make_chime(660.0, 880.0, 0.10, sr, 0.12), q2_start + 0.45, gain=1.0)
        if t2_start is not None and len(w_t2) > 0:
            add_at(w_t2, t2_start, gain=0.88)

        # Soft limiter to prevent clipping during overlap
        peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
        if peak > 0.95:
            mix = mix * (0.95 / peak)
        pcm = (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        wav_bytes = buf.getvalue()
        cache_wav.write_bytes(wav_bytes)
        cache_meta.write_text(json.dumps({"t0": t0, "t_end": t_end}), encoding="utf-8")
        return wav_bytes, t0, t_end


LIVE_ENGINE_URL = "http://127.0.0.1:8766"


def _proxy_live(method: str, subpath: str, body: Optional[Dict[str, Any]] = None, timeout: float = 90.0) -> Tuple[int, Any]:
    url = LIVE_ENGINE_URL + subpath
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return int(r.status), json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return int(e.code), json.loads(e.read().decode("utf-8"))
        except Exception:
            return int(e.code), {"connected": False, "error": str(e)}
    except Exception as e:
        return 503, {"connected": False, "error": f"远端推理引擎未连接 ({LIVE_ENGINE_URL}): {e}"}


def render_single_tts_wav(text: str, lang: str = "auto") -> bytes:
    """Synthesize a crisp Chinese (Huihui) or English (Zira) WAV using Windows SAPI."""
    clean = str(text or "").strip()[:500]
    if not clean:
        clean = "Okay."
    is_zh = (lang == "zh") or (lang == "auto" and any("\u4e00" <= ch <= "\u9fff" for ch in clean))
    voice = "Huihui" if is_zh else "Zira"
    ck = hashlib.sha256(f"tts|{voice}|{clean}".encode("utf-8")).hexdigest()[:16]
    cache_wav = AUDIO_CACHE_DIR / f"tts_{voice}_{ck}.wav"
    if cache_wav.exists():
        return cache_wav.read_bytes()
    with _AUDIO_LOCK:
        if cache_wav.exists():
            return cache_wav.read_bytes()
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "say.wav"
            _synth_sapi_wavs([(voice, clean, out_p)])
            wav_bytes = out_p.read_bytes()
        cache_wav.write_bytes(wav_bytes)
        return wav_bytes


def make_handler(
    cases_index: List[Dict[str, Any]],
    cases_detail: Dict[str, Dict[str, Any]],
    sandbox: LiveSkillSandbox,
):
    index_html = (DEMO_DIR / "static" / "index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                html = (DEMO_DIR / "static" / "index.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if path == "/api/health":
                self._send_json({"ok": True, "cases": len(cases_index), "sandbox_steps": sandbox.step_count})
                return
            if path == "/api/cases":
                self._send_json({"total": len(cases_index), "cases": cases_index})
                return
            if path.startswith("/api/case/"):
                cid = path[len("/api/case/"):]
                item = cases_detail.get(cid)
                if item is None:
                    self._send_json({"error": "case not found"}, status=404)
                else:
                    self._send_json(item)
                return
            if path.startswith("/api/audio/"):
                parts = path[len("/api/audio/"):].strip("/").split("/")
                if len(parts) == 2:
                    cid, arm_name = parts
                    item = cases_detail.get(cid)
                    if item is not None:
                        try:
                            wav_bytes, t0, t_end = render_duplex_mix_wav(item, arm_name)
                            total = len(wav_bytes)
                            rng = self.headers.get("Range")
                            if rng and rng.startswith("bytes="):
                                spec = rng[6:].split(",")[0].strip()
                                lo_s, hi_s = (spec.split("-", 1) + [""])[:2]
                                start = int(lo_s) if lo_s else 0
                                end = int(hi_s) if hi_s else total - 1
                                start = max(0, min(start, total - 1))
                                end = max(start, min(end, total - 1))
                                chunk = wav_bytes[start : end + 1]
                                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                                self.send_header("Content-Type", "audio/wav")
                                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                                self.send_header("Content-Length", str(len(chunk)))
                                self.send_header("Accept-Ranges", "bytes")
                                self.send_header("X-Timeline-Start", f"{t0:.4f}")
                                self.send_header("X-Timeline-End", f"{t_end:.4f}")
                                self.end_headers()
                                self.wfile.write(chunk)
                                return
                            self.send_response(HTTPStatus.OK)
                            self.send_header("Content-Type", "audio/wav")
                            self.send_header("Content-Length", str(total))
                            self.send_header("X-Timeline-Start", f"{t0:.4f}")
                            self.send_header("X-Timeline-End", f"{t_end:.4f}")
                            self.send_header("Accept-Ranges", "bytes")
                            self.end_headers()
                            self.wfile.write(wav_bytes)
                            return
                        except Exception as exc:
                            self._send_json({"error": str(exc)}, status=500)
                            return
                self._send_json({"error": "audio not found"}, status=404)
                return
            if path == "/api/sandbox/state":
                self._send_json(sandbox._snapshot())
                return
            if path == "/api/live/status":
                code, obj = _proxy_live("GET", "/health", timeout=5.0)
                self._send_json(obj, status=200 if code == 200 else 200)
                return
            self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                body = {}
            if parsed.path == "/api/sandbox/step":
                scene = str(body.get("scene", "av_early"))
                count = int(body.get("count", 10))
                override_y = body.get("override_y", None)
                self._send_json(sandbox.step_batch(scene, count, override_y))
                return
            if parsed.path == "/api/sandbox/reset":
                self._send_json(sandbox.reset())
                return
            if parsed.path == "/api/live/ask":
                code, obj = _proxy_live("POST", "/ask", body, timeout=120.0)
                self._send_json(obj, status=code)
                return
            if parsed.path == "/api/live/interrupt":
                code, obj = _proxy_live("POST", "/interrupt_check", body, timeout=120.0)
                self._send_json(obj, status=code)
                return
            if parsed.path == "/api/live/feedback":
                code, obj = _proxy_live("POST", "/feedback", body, timeout=30.0)
                self._send_json(obj, status=code)
                return
            if parsed.path == "/api/live/reset":
                code, obj = _proxy_live("POST", "/reset", body, timeout=15.0)
                self._send_json(obj, status=code)
                return
            if parsed.path == "/api/tts":
                try:
                    wav_bytes = render_single_tts_wav(str(body.get("text", "")), str(body.get("lang", "auto")))
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(wav_bytes)))
                    self.end_headers()
                    self.wfile.write(wav_bytes)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                return
            self._send_json({"error": "not found"}, status=404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-Duplex Decision Gate & Self-Evolving Skill Bank Demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open browser automatically")
    args = parser.parse_args()

    print("[Demo] Loading 173 verified full-duplex replays & 4-scenario streaming audio...")
    cases_index, cases_detail = load_replay_studio_data()
    sandbox = LiveSkillSandbox()
    print(f"[Demo] Ready: {len(cases_index)} live replays | {sum(len(v) for v in sandbox.scenes.values())} streaming utterances.")
    url = f"http://{args.host}:{args.port}"
    print(f"[Demo] Serving on {url}  (Press Ctrl+C to stop)")

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(cases_index, cases_detail, sandbox))
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Demo] Stopped cleanly.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
