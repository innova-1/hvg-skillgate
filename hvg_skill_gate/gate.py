"""hvg_skill_gate: Hierarchical Validation-Gated Episodic Skill Consolidation (G2_hier_safe_clipped).

Zero-extra-embedding-memory, microsecond-routed, millisecond-consolidated self-evolving
decision heads for frozen foundation models (PyTorch / Hugging Face / NumPy compatible).

Core mechanisms:
  1. Unsupervised centered prototype router with 3-step EMA context (no domain IDs).
  2. Single-copy shared feature store (skill slots hold only integer index references -> 0 extra embedding bytes).
  3. Two-level hierarchical proximal residual consolidation:
       - Level 1 (Global): w_glob = w_0 + dw_glob anchored to frozen static head w_0
       - Level 2 (Skill k): w_k = w_glob + dw_k solved in Representer/Cholesky row-space (N < d)
  4. Bounded split-conformal +1 finite-sample negative quantile calibration (0 infinite thresholds)
     coupled with a strictly causal 65/35 chronological shadow validation gate enforcing FPR non-regression.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit


@dataclass
class GateConfig:
    target_fpr: float = 0.10
    guard_fpr: float = 0.12
    fpr_penalty: float = 0.5
    lam_w: float = 10.0
    lam_b: float = 0.5
    anchor_neg: int = 10
    n_min: int = 24
    min_class: int = 6
    gammas: Tuple[float, ...] = (0.0, 0.5, 1.0)
    margin: float = 0.005
    slot_cap: int = 400
    k_max: int = 6
    cos_thresh: float = 0.25
    centroid_lr: float = 0.05
    ema_beta: float = 0.5
    ctx_hist_weight: float = 0.75
    milestones: Tuple[int, ...] = (24, 39, 54)
    milestone_step: int = 25

    @property
    def matched_cap(self) -> int:
        return self.k_max * self.slot_cap


@dataclass
class DecisionResult:
    score: float
    trigger: bool
    slot_id: int
    cos_sim: float
    spawned_new_slot: bool
    used_specialist: bool
    route_us: float


@dataclass
class ConsolidationEvent:
    scope: str  # "global" or "slot"
    slot_id: int
    n_records: int
    promoted: bool
    gamma: float
    val_ba: float
    val_fpr: float
    anchor_val_ba: float
    anchor_val_fpr: float
    elapsed_ms: float
    reason: str


@dataclass
class _SkillSlot:
    slot_id: int
    centroid: np.ndarray
    indices: deque = field(default_factory=deque)
    seen: int = 0
    specialist_b: Optional[float] = None
    specialist_w: Optional[np.ndarray] = None
    last_gamma: float = 0.0
    promotions: int = 0
    attempts: int = 0
    last_ms: float = 0.0
    last_reason: str = "warmup"
    label_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def is_active(self) -> bool:
        return self.specialist_w is not None and self.specialist_b is not None


def _is_milestone(count: int, milestones: Tuple[int, ...], step: int) -> bool:
    if count in milestones:
        return True
    last = milestones[-1]
    return count > last and (count - last) % step == 0


def _fit_proximal_residual(
    x: np.ndarray,
    offset: np.ndarray,
    y: np.ndarray,
    lam_w: float,
    lam_b: float,
) -> Optional[Tuple[float, np.ndarray]]:
    """Solve class-balanced L2-anchored logistic residual via Representer/Cholesky row-space."""
    n, d = x.shape
    y = np.asarray(y, dtype=np.float64)
    n1 = int(np.sum(y > 0.5))
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return None
    weight = np.where(y > 0.5, 0.5 / n1, 0.5 / n0)

    use_cholesky = n < d and n <= 1000
    design = x
    if use_cholesky:
        try:
            L = np.linalg.cholesky(x @ x.T)
            diag = L.diagonal()
            if diag.min() >= 1e-5 * max(diag.max(), 1e-12):
                design = L
        except np.linalg.LinAlgError:
            design = x

    def obj(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        b = theta[0]
        w = theta[1:]
        z = offset + b + design @ w
        err = weight * (expit(z) - y)
        grad = np.empty_like(theta)
        grad[0] = float(np.sum(err)) + lam_b * b
        grad[1:] = err @ design + lam_w * w
        loss = (
            float(weight @ (np.logaddexp(0.0, z) - y * z))
            + 0.5 * lam_w * float(w @ w)
            + 0.5 * lam_b * float(b * b)
        )
        return loss, grad

    opt = minimize(
        obj,
        np.zeros(design.shape[1] + 1, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400, "gtol": 1e-6, "ftol": 1e-12, "maxcor": 10},
    )
    if not opt.success or not np.all(np.isfinite(opt.x)):
        return None
    b_hat = float(opt.x[0])
    if design is not x:
        alpha = solve_triangular(design.T, opt.x[1:], lower=False)
        w_hat = alpha @ x
    else:
        w_hat = opt.x[1:].copy()
    if not (math.isfinite(b_hat) and np.all(np.isfinite(w_hat))):
        return None
    return b_hat, w_hat.astype(np.float64, copy=False)


def _calibrate_bias_bounded_conformal(
    scores_neg_no_bias: np.ndarray,
    scaled_b: float,
    target_fpr: float,
    anchor_neg: int,
    use_conformal_plus_one: bool = True,
) -> float:
    """Exact S16b/S20b bounded order-statistic intercept calibration: min(a * b, -q).

    scores_neg_no_bias: anchor_offset + gamma * (x_neg @ w) (excluding intercept b).
    scaled_b: gamma * b_hat.
    """
    n_neg = int(len(scores_neg_no_bias))
    if n_neg == 0:
        return 0.0
    if use_conformal_plus_one:
        # Exact S20b calibrate_final: clipped finite-sample +1 order statistic
        sorted_asc = np.sort(scores_neg_no_bias)
        req_rank = int(math.ceil((1 - Fraction(str(target_fpr))) * (n_neg + 1)))
        rank = min(n_neg, max(1, req_rank))
        threshold = float(sorted_asc[rank - 1])
        limit = -threshold
    else:
        # Exact S16b shadow calibrate: empirical allowed-FP cutoff on completed negatives
        sorted_desc = np.sort(scores_neg_no_bias)[::-1]
        allowed = min(n_neg - 1, max(0, int(target_fpr * n_neg)))
        limit = -float(sorted_desc[allowed])
    shrink = n_neg / (n_neg + float(anchor_neg))
    return float(min(scaled_b * shrink, limit))


def _eval_ba_fpr(scores: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    pred = scores > 0.0
    pos = y > 0.5
    neg = ~pos
    tpr = float(np.mean(pred[pos])) if np.any(pos) else 0.0
    fpr = float(np.mean(pred[neg])) if np.any(neg) else 0.0
    return 0.5 * (tpr + (1.0 - fpr)), fpr


class HierarchicalSkillGate:
    """Unified G2_hier_safe_clipped online self-evolving decision gate."""

    def __init__(
        self,
        dim: int,
        config: Optional[GateConfig] = None,
        scaler_mean: Optional[np.ndarray] = None,
        scaler_std: Optional[np.ndarray] = None,
    ) -> None:
        self.dim = int(dim)
        self.cfg = config or GateConfig()
        self.scaler_mean = (
            np.zeros(self.dim, dtype=np.float64)
            if scaler_mean is None
            else np.asarray(scaler_mean, dtype=np.float64)
        )
        self.scaler_std = (
            np.ones(self.dim, dtype=np.float64)
            if scaler_std is None
            else np.maximum(np.asarray(scaler_std, dtype=np.float64), 1e-6)
        )
        self.reset()

    def reset(self) -> None:
        # Single-copy shared append-only feature store (capped at matched_cap)
        self._store_x: List[np.ndarray] = []
        self._store_z0: List[float] = []
        self._store_y: List[int] = []
        self._store_base_id: int = 0
        self._next_id: int = 0

        # Live global head (anchored to frozen static w_0)
        self.global_b: float = 0.0
        self.global_w: np.ndarray = np.zeros(self.dim, dtype=np.float64)
        self.global_seen: int = 0
        self.global_promotions: int = 0
        self.global_attempts: int = 0

        # Unsupervised prototype router & skill slots
        self._hist_u: deque = deque(maxlen=3)
        self.slots: List[_SkillSlot] = []
        self.events: deque = deque(maxlen=256)

    def _to_numpy(self, x: Any, copy: bool = False) -> np.ndarray:
        if hasattr(x, "detach"):
            x = x.detach().cpu().numpy()
        arr = np.array(x, dtype=np.float64, copy=copy).reshape(-1)
        if arr.shape[0] != self.dim:
            raise ValueError(f"Expected feature dim {self.dim}, got {arr.shape[0]}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Feature vector contains non-finite values")
        return arr

    def _standardize_unit(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.scaler_mean) / self.scaler_std
        norm = float(np.linalg.norm(z))
        return z / norm if norm > 1e-12 else z

    def _route(self, x_std_unit: np.ndarray) -> Tuple[int, float, bool]:
        # Exact S17 recursive EMA: ema = h[0]; for h_i in h[1:]: ema = (1-beta)*ema + beta*h_i
        if self._hist_u:
            hist_list = list(self._hist_u)
            ema = hist_list[0]
            beta = self.cfg.ema_beta
            for prev in hist_list[1:]:
                ema = (1.0 - beta) * ema + beta * prev
            u = self.cfg.ctx_hist_weight * ema + (1.0 - self.cfg.ctx_hist_weight) * x_std_unit
        else:
            u = x_std_unit.copy()
        unorm = float(np.linalg.norm(u))
        if unorm > 1e-12:
            u = u / unorm
        self._hist_u.append(x_std_unit.copy())

        if not self.slots:
            slot = _SkillSlot(slot_id=0, centroid=u.copy(), indices=deque(maxlen=self.cfg.slot_cap))
            self.slots.append(slot)
            return 0, 1.0, True

        sims = [float(np.dot(u, s.centroid)) for s in self.slots]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]
        if best_sim < self.cfg.cos_thresh and len(self.slots) < self.cfg.k_max:
            new_id = len(self.slots)
            slot = _SkillSlot(slot_id=new_id, centroid=u.copy(), indices=deque(maxlen=self.cfg.slot_cap))
            self.slots.append(slot)
            return new_id, best_sim, True

        c = (1.0 - self.cfg.centroid_lr) * self.slots[best_idx].centroid + self.cfg.centroid_lr * u
        cn = float(np.linalg.norm(c))
        if cn > 1e-12:
            self.slots[best_idx].centroid = c / cn
        return best_idx, best_sim, False

    def predict(self, x: Any, z0: float) -> DecisionResult:
        """Strictly causal inference: route x -> score using specialist snapshot or live global."""
        t0 = time.perf_counter_ns()
        x_np = self._to_numpy(x)
        x_unit = self._standardize_unit(x_np)
        slot_id, cos_sim, spawned = self._route(x_unit)
        slot = self.slots[slot_id]
        if slot.is_active:
            score = float((z0 + float(slot.specialist_w @ x_np)) + slot.specialist_b)
            used_spec = True
        else:
            score = float((z0 + float(self.global_w @ x_np)) + self.global_b)
            used_spec = False
        route_us = (time.perf_counter_ns() - t0) / 1e3
        return DecisionResult(
            score=score,
            trigger=bool(score > 0.0),
            slot_id=slot_id,
            cos_sim=cos_sim,
            spawned_new_slot=spawned,
            used_specialist=used_spec,
            route_us=route_us,
        )

    def _append_shared(self, x_np: np.ndarray, z0: float, y: int) -> int:
        rec_id = self._next_id
        self._next_id += 1
        self._store_x.append(x_np)
        self._store_z0.append(float(z0))
        self._store_y.append(int(y))
        if len(self._store_x) > self.cfg.matched_cap:
            self._store_x.pop(0)
            self._store_z0.pop(0)
            self._store_y.pop(0)
            self._store_base_id += 1
        return rec_id

    def _gather_by_ids(self, ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        valid = [i - self._store_base_id for i in ids if i >= self._store_base_id]
        xs = np.stack([self._store_x[k] for k in valid], axis=0)
        z0s = np.asarray([self._store_z0[k] for k in valid], dtype=np.float64)
        ys = np.asarray([self._store_y[k] for k in valid], dtype=np.int64)
        return xs, z0s, ys

    def _consolidate_gate(
        self,
        xs: np.ndarray,
        anchor_offsets: np.ndarray,
        ys: np.ndarray,
        enforce_fpr_non_regression: bool,
        use_conformal_plus_one: bool,
    ) -> Tuple[bool, float, Optional[float], Optional[np.ndarray], Dict[str, float], str]:
        n = len(ys)
        n_pos = int(np.sum(ys > 0.5))
        n_neg = n - n_pos
        if n < self.cfg.n_min or n_pos < self.cfg.min_class or n_neg < self.cfg.min_class:
            return False, 0.0, None, None, {}, "insufficient_support"

        split = int(math.floor(0.65 * n))
        x_tr, off_tr, y_tr = xs[:split], anchor_offsets[:split], ys[:split]
        x_va, off_va, y_va = xs[split:], anchor_offsets[split:], ys[split:]
        if int(np.sum(y_tr > 0.5)) in (0, len(y_tr)) or int(np.sum(y_va > 0.5)) in (0, len(y_va)):
            return False, 0.0, None, None, {}, "single_class_split"

        fit_tr = _fit_proximal_residual(x_tr, off_tr, y_tr, self.cfg.lam_w, self.cfg.lam_b)
        if fit_tr is None:
            return False, 0.0, None, None, {}, "fit_failed"
        b_tr, w_tr = fit_tr

        base_ba, base_fpr = _eval_ba_fpr(off_va, y_va)
        base_obj = base_ba - self.cfg.fpr_penalty * max(0.0, base_fpr - self.cfg.guard_fpr)

        best_gamma = 0.0
        best_obj = base_obj
        best_ba, best_fpr = base_ba, base_fpr
        rejected_by_fpr = False

        tr_neg_mask = y_tr < 0.5
        for gamma in self.cfg.gammas:
            if gamma <= 0.0:
                continue
            raw_tr_neg_nobias = off_tr[tr_neg_mask] + gamma * (x_tr[tr_neg_mask] @ w_tr)
            b_shadow = _calibrate_bias_bounded_conformal(
                raw_tr_neg_nobias, gamma * b_tr, self.cfg.target_fpr, self.cfg.anchor_neg, use_conformal_plus_one=False
            )
            va_scores = (off_va + gamma * (x_va @ w_tr)) + b_shadow
            va_ba, va_fpr = _eval_ba_fpr(va_scores, y_va)
            va_obj = va_ba - self.cfg.fpr_penalty * max(0.0, va_fpr - self.cfg.guard_fpr)
            if va_obj >= base_obj + self.cfg.margin:
                if enforce_fpr_non_regression and va_fpr > max(base_fpr, self.cfg.target_fpr):
                    rejected_by_fpr = True
                    continue
                if va_obj > best_obj + 1e-12:
                    best_obj = va_obj
                    best_gamma = gamma
                    best_ba, best_fpr = va_ba, va_fpr

        stats = {
            "val_ba": best_ba,
            "val_fpr": best_fpr,
            "anchor_val_ba": base_ba,
            "anchor_val_fpr": base_fpr,
        }
        if best_gamma <= 0.0:
            reason = "fpr_guard_blocked" if rejected_by_fpr else "below_margin"
            return False, 0.0, None, None, stats, reason

        # Full-buffer refit & exact S20b bounded order-statistic calibration
        fit_full = _fit_proximal_residual(xs, anchor_offsets, ys, self.cfg.lam_w, self.cfg.lam_b)
        if fit_full is None:
            return False, 0.0, None, None, stats, "refit_failed"
        b_full, w_full = fit_full
        neg_mask = ys < 0.5
        raw_full_neg_nobias = anchor_offsets[neg_mask] + best_gamma * (xs[neg_mask] @ w_full)
        b_final = _calibrate_bias_bounded_conformal(
            raw_full_neg_nobias,
            best_gamma * b_full,
            self.cfg.target_fpr,
            self.cfg.anchor_neg,
            use_conformal_plus_one=use_conformal_plus_one,
        )
        return (
            True,
            best_gamma,
            float(b_final),
            (best_gamma * w_full).astype(np.float64),
            stats,
            "promoted",
        )

    def observe_feedback(
        self,
        x: Any,
        z0: float,
        y: int,
        slot_id: int,
        scene_tag: Optional[str] = None,
    ) -> List[ConsolidationEvent]:
        """Record strictly post-decision feedback atomically and consolidate on milestones."""
        # Validate ALL inputs BEFORE mutating any internal state
        if isinstance(slot_id, bool) or not isinstance(slot_id, int) or slot_id < 0 or slot_id >= len(self.slots):
            raise IndexError(f"Invalid slot_id {slot_id}; valid range is [0, {len(self.slots) - 1}]")
        if not math.isfinite(float(z0)):
            raise ValueError(f"Non-finite z0: {z0}")
        if isinstance(y, bool) or int(y) not in (0, 1):
            raise ValueError(f"Expected binary label y in {{0, 1}}, got {y}")
        x_np = self._to_numpy(x, copy=True)

        rec_id = self._append_shared(x_np, float(z0), int(y))
        self.global_seen += 1
        slot = self.slots[slot_id]
        slot.indices.append(rec_id)
        slot.seen += 1
        if scene_tag:
            slot.label_counts[scene_tag] = slot.label_counts.get(scene_tag, 0) + 1

        fired: List[ConsolidationEvent] = []

        # Level 1: Global head consolidation (matched capacity)
        if _is_milestone(self.global_seen, self.cfg.milestones, self.cfg.milestone_step):
            t0 = time.perf_counter_ns()
            self.global_attempts += 1
            xs = np.stack(self._store_x, axis=0)
            z0s = np.asarray(self._store_z0, dtype=np.float64)
            ys = np.asarray(self._store_y, dtype=np.int64)
            ok, gamma, b_new, w_new, st, reason = self._consolidate_gate(
                xs, z0s, ys, enforce_fpr_non_regression=False, use_conformal_plus_one=False
            )
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            if ok and b_new is not None and w_new is not None:
                self.global_b = b_new
                self.global_w = w_new
                self.global_promotions += 1
            else:
                self.global_b = 0.0
                self.global_w = np.zeros(self.dim, dtype=np.float64)
            ev = ConsolidationEvent(
                scope="global",
                slot_id=-1,
                n_records=len(ys),
                promoted=ok,
                gamma=gamma,
                val_ba=st.get("val_ba", 0.0),
                val_fpr=st.get("val_fpr", 0.0),
                anchor_val_ba=st.get("anchor_val_ba", 0.0),
                anchor_val_fpr=st.get("anchor_val_fpr", 0.0),
                elapsed_ms=dt_ms,
                reason=reason,
            )
            self.events.append(ev)
            fired.append(ev)

        # Level 2: Slot specialist consolidation anchored to LIVE global head
        if _is_milestone(slot.seen, self.cfg.milestones, self.cfg.milestone_step):
            t0 = time.perf_counter_ns()
            slot.attempts += 1
            xs, z0s, ys = self._gather_by_ids(list(slot.indices))
            z_glob = z0s + self.global_b + xs @ self.global_w
            ok, gamma, db_k, dw_k, st, reason = self._consolidate_gate(
                xs, z_glob, ys, enforce_fpr_non_regression=True, use_conformal_plus_one=True
            )
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            slot.last_ms = dt_ms
            slot.last_reason = reason
            slot.last_gamma = gamma
            if ok and db_k is not None and dw_k is not None:
                # Snapshot combined head to protect from future global drift
                slot.specialist_b = float(self.global_b + db_k)
                slot.specialist_w = (self.global_w + dw_k).astype(np.float64)
                slot.promotions += 1
            else:
                # Seamlessly fall back to live global head
                slot.specialist_b = None
                slot.specialist_w = None
            ev = ConsolidationEvent(
                scope="slot",
                slot_id=slot.slot_id,
                n_records=len(ys),
                promoted=ok,
                gamma=gamma,
                val_ba=st.get("val_ba", 0.0),
                val_fpr=st.get("val_fpr", 0.0),
                anchor_val_ba=st.get("anchor_val_ba", 0.0),
                anchor_val_fpr=st.get("anchor_val_fpr", 0.0),
                elapsed_ms=dt_ms,
                reason=reason,
            )
            self.events.append(ev)
            fired.append(ev)

        return fired

    def export_state(self) -> Dict[str, Any]:
        """JSON-serializable live diagnostic snapshot."""
        head_bytes = (self.dim + 1) * 4  # FP32 bytes per linear head
        return {
            "dim": self.dim,
            "shared_store_size": len(self._store_x),
            "shared_store_cap": self.cfg.matched_cap,
            "extra_slot_embedding_bytes": 0,
            "head_bytes_fp32": head_bytes,
            "global": {
                "seen": self.global_seen,
                "active": bool(np.linalg.norm(self.global_w) > 0 or abs(self.global_b) > 0),
                "promotions": self.global_promotions,
                "attempts": self.global_attempts,
                "weight_norm": float(np.linalg.norm(self.global_w)),
            },
            "slots": [
                {
                    "slot_id": s.slot_id,
                    "seen": s.seen,
                    "buffer_refs": len(s.indices),
                    "active_buffer_refs": sum(1 for idx in s.indices if idx >= self._store_base_id),
                    "active_specialist": s.is_active,
                    "last_gamma": s.last_gamma,
                    "promotions": s.promotions,
                    "attempts": s.attempts,
                    "last_ms": round(s.last_ms, 2),
                    "last_reason": s.last_reason,
                    "scene_distribution": s.label_counts,
                    "head_bytes_fp32": head_bytes if s.is_active else 0,
                }
                for s in self.slots
            ],
            "recent_events": [
                {
                    "scope": e.scope,
                    "slot_id": e.slot_id,
                    "n_records": e.n_records,
                    "promoted": e.promoted,
                    "gamma": e.gamma,
                    "val_ba": round(e.val_ba * 100.0, 2),
                    "val_fpr": round(e.val_fpr * 100.0, 2),
                    "anchor_val_ba": round(e.anchor_val_ba * 100.0, 2),
                    "elapsed_ms": round(e.elapsed_ms, 2),
                    "reason": e.reason,
                }
                for e in list(self.events)[-12:]
            ],
        }
