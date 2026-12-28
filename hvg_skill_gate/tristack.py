"""Zero-hyperparameter K-class (K >= 2) Three-Way Proper Convex LOO Simplex Stacking.

Implements `TriStackSkillBank` from S39 (multi-class K=4,8,16) and S40 (binary K=2):
  - Single-copy shared replay store (slots store integer indices only; 0 extra slot feature bytes).
  - Unweighted strictly proper cross-entropy (omega_i = 1) along a fixed log-spaced ridge path
    in exact thin-SVD row space.
  - Exact 1-step Newton LOO logits for both global and local branches.
  - 10-variable strictly convex simplex stacking combining:
        (Stay Static, Share Globally, Specialize Locally across lambda_1..lambda_8)
    which algebraically collapses into ONE single O(d*K) linear residual head at inference time.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, lapack
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, softmax


LAMBDA_PATH: Tuple[float, ...] = (100.0, 30.0, 10.0, 3.0, 1.0, 0.3, 0.1, 0.03)
BIAS_SCALE: float = 0.05


def _unit_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-12 else np.zeros_like(v)


def _geometric_milestones(cap: int) -> Tuple[set, int]:
    """Exact floor(1.5^k) >= 4 milestones up to `cap`, plus last milestone."""
    out = set()
    last = 4
    k = 0
    while True:
        n = int(math.floor(1.5 ** k))
        if n > cap:
            break
        if n >= 4:
            out.add(n)
            last = n
        k += 1
    return out, last


def is_cadence_due(step: int, milestones: set, last_milestone: int, periodic_step: int) -> bool:
    """Open-ended update clock: geometric floor(1.5^k) up to last_milestone, then periodic forever."""
    if step <= last_milestone:
        return step in milestones
    return ((step - last_milestone) % max(1, periodic_step)) == 0


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1}."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = int(np.nonzero(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    return np.maximum(v - theta, 0.0)


def solve_convex_simplex_ce(
    z_loo: np.ndarray,
    y: np.ndarray,
    allow_mask: Optional[np.ndarray] = None,
    max_iter: int = 400,
    tol: float = 1e-9,
) -> Tuple[np.ndarray, float]:
    """Minimize unweighted cross-entropy over w in Delta^M on LOO logits `z_loo`.

    Args:
        z_loo: shape (n, M) for binary K=2 logits, or (n, M, K) for K-class logits.
        y: integer labels of shape (n,) in {0..K-1} (or {0,1} for binary).
        allow_mask: optional bool mask of shape (M,) restricting active simplex coordinates.

    Returns:
        (w_star, kkt_gap) where w_star sums to 1, w_star >= 0, and
        kkt_gap = max_{j allowed} (grad @ w_star - grad_j).
    """
    is_binary = (z_loo.ndim == 2)
    n = z_loo.shape[0]
    m = z_loo.shape[1]
    if allow_mask is None:
        allow_mask = np.ones(m, dtype=bool)
    else:
        allow_mask = np.asarray(allow_mask, dtype=bool).copy()
    assert allow_mask.any(), "At least one simplex coordinate must be allowed."
    active = np.flatnonzero(allow_mask)

    if is_binary:
        Z = z_loo[:, active]  # (n, ma)
        sgn = 1.0 - 2.0 * y.astype(np.float64)  # +1 if y=0, -1 if y=1

        def loss_and_grad(wa: np.ndarray) -> Tuple[float, np.ndarray]:
            eta = Z @ wa
            val = float(np.mean(np.logaddexp(0.0, sgn * eta)))
            p = expit(eta)
            g = (Z.T @ (p - y)) / float(n)
            return val, g
    else:
        Z = z_loo[:, active, :]  # (n, ma, K)
        rows = np.arange(n)

        def loss_and_grad(wa: np.ndarray) -> Tuple[float, np.ndarray]:
            eta = np.tensordot(Z, wa, axes=([1], [0]))  # (n, K)
            lsm = log_softmax(eta, axis=1)
            val = float(-np.mean(lsm[rows, y]))
            prob = np.exp(lsm)
            prob[rows, y] -= 1.0
            g = np.einsum("nmk,nk->m", Z, prob) / float(n)
            return val, g

    ma = len(active)
    wa = np.zeros(ma, dtype=np.float64)
    wa[0] = 1.0  # Anchor initialization (deterministic)
    f_cur, g_cur = loss_and_grad(wa)

    # Fast exact projected Barzilai-Borwein + Armijo backtracking on the simplex
    step = 1.0
    for _ in range(max_iter):
        kkt = float(np.max(float(g_cur @ wa) - g_cur))
        if kkt <= tol:
            break
        # Projected gradient step with backtracking
        alpha = step
        accepted = False
        for _bt in range(30):
            cand = _project_simplex(wa - alpha * g_cur)
            d = cand - wa
            dd = float(d @ d)
            if dd <= 1e-24:
                accepted = True
                break
            f_new, g_new = loss_and_grad(cand)
            if f_new <= f_cur + 1e-4 * float(g_cur @ d):
                dg = g_new - g_cur
                denom = float(d @ dg)
                step = float(np.clip(dd / denom, 1e-4, 1e4)) if denom > 1e-16 else min(alpha * 2.0, 1e3)
                wa, f_cur, g_cur = cand, f_new, g_new
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    kkt_gap = float(max(0.0, np.max(float(g_cur @ wa) - g_cur)))
    # Polish with SLSQP if KKT gap > 1e-7
    if kkt_gap > 1e-7 and ma > 1:
        res = minimize(
            loss_and_grad,
            wa,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * ma,
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(ma)}],
            options={"ftol": 1e-14, "maxiter": 200},
        )
        cand = _project_simplex(res.x)
        f_cand, g_cand = loss_and_grad(cand)
        if f_cand <= f_cur + 1e-12:
            wa, f_cur, g_cur = cand, f_cand, g_cand
            kkt_gap = float(max(0.0, np.max(float(g_cur @ wa) - g_cur)))

    w_full = np.zeros(m, dtype=np.float64)
    w_full[active] = wa
    return w_full, kkt_gap


def fit_binary_ridge_loo(
    X_norm: np.ndarray,
    offset: np.ndarray,
    y: np.ndarray,
    scale: float,
    lam_path: Sequence[float] = LAMBDA_PATH,
    bias_scale: float = BIAS_SCALE,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Exact damped-Newton binary ridge along descending `lam_path` + 1-step Newton LOO logits.

    Returns:
        (heads, z_loo) where heads[m] is shape (d+1,) = [b, w] in unscaled feature coordinates,
        and z_loo is shape (n, len(lam_path)) containing exact 1-step Newton LOO logits.
    """
    n = len(y)
    K = X_norm @ X_norm.T + 1.0 / bias_scale
    sgn = 1.0 - 2.0 * y.astype(np.float64)
    heads: List[np.ndarray] = []
    z_loo = np.zeros((n, len(lam_path)), dtype=np.float64)
    a = np.zeros(n, dtype=np.float64)

    for idx, lam in enumerate(lam_path):
        z = K @ a

        def loss(v: np.ndarray, u: np.ndarray) -> float:
            return float(np.sum(np.logaddexp(0.0, sgn * (offset + u))) + 0.5 * lam * float(v @ u))

        for _ in range(100):
            eta = offset + z
            root = np.sqrt(expit(eta) * expit(-eta))
            B = (root[:, None] * K) * root[None, :]
            B.flat[:: n + 1] += lam
            L = cholesky(B, lower=True, overwrite_a=True, check_finite=False)
            r = (y - expit(eta)) - lam * a
            step = (r - root * cho_solve((L, True), root * (K @ r), check_finite=False)) / lam
            dz = K @ step
            val = loss(a, z)
            dec = float(r @ dz)
            if dec <= max(1e-12, 1e-13 * abs(val)):
                break
            t = 1.0
            while loss(a + t * step, z + t * dz) > val - 1e-4 * t * dec:
                t *= 0.5
                if t <= np.finfo(float).eps:
                    break
            a = a + t * step
            z = K @ a

        eta = offset + K @ a
        root = np.sqrt(expit(eta) * expit(-eta))
        B = (root[:, None] * K) * root[None, :]
        B.flat[:: n + 1] += lam
        L = cholesky(B, lower=True, overwrite_a=True, check_finite=False)
        inv, info = lapack.dpotri(L, lower=True)
        assert info == 0
        rest = np.clip(lam * inv.diagonal(), 1e-12, 1.0)
        h = np.maximum(0.0, 1.0 - rest)
        change = (h / rest) * np.where(y == 0, 1.0 / expit(-eta), -1.0 / expit(eta))
        z_loo[:, idx] = eta + change
        heads.append(np.r_[float(a.sum()) / bias_scale, (a @ X_norm) / scale])

    return heads, z_loo


def fit_multiclass_ridge_loo(
    X_norm: np.ndarray,
    offset: np.ndarray,
    y: np.ndarray,
    scale: float,
    num_classes: int,
    lam_path: Sequence[float] = LAMBDA_PATH,
    bias_scale: float = BIAS_SCALE,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Exact thin-SVD K-class ridge along descending `lam_path` + 1-step Newton LOO logits.

    Returns:
        (heads, z_loo) where heads[m] is shape (K, d+1) = [b_c, w_c] in unscaled feature space,
        and z_loo is shape (n, len(lam_path), K) containing numerically safe 1-step Newton LOO logits.
    """
    n, d = X_norm.shape
    K = int(num_classes)
    Phi = np.column_stack((np.full(n, 1.0 / math.sqrt(bias_scale)), X_norm))  # (n, d+1)
    U, svals, Vt = np.linalg.svd(Phi, full_matrices=False)
    keep = svals > 1e-12
    Z = U[:, keep] * svals[keep]  # (n, r)
    V = Vt[keep, :]  # (r, d+1)
    r = Z.shape[1]
    rows = np.arange(n)

    heads: List[np.ndarray] = []
    z_loo = np.zeros((n, len(lam_path), K), dtype=np.float64)
    theta = np.zeros((r, K), dtype=np.float64)

    for idx, lam in enumerate(lam_path):

        def obj_and_grad(flat: np.ndarray) -> Tuple[float, np.ndarray]:
            T = flat.reshape(r, K)
            eta = offset + Z @ T
            lsm = log_softmax(eta, axis=1)
            val = float(-np.sum(lsm[rows, y]) + 0.5 * lam * float(np.sum(T * T)))
            prob = np.exp(lsm)
            prob[rows, y] -= 1.0
            G = Z.T @ prob + lam * T
            return val, G.ravel()

        res = minimize(
            obj_and_grad,
            theta.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 400},
        )
        theta = res.x.reshape(r, K)
        eta = offset + Z @ theta
        prob = softmax(eta, axis=1)

        # Numerically safe per-class 1-step Newton LOO (no division by tiny p*(1-p))
        loo_eta = np.empty_like(eta)
        for c in range(K):
            wc = prob[:, c] * (1.0 - prob[:, c])
            Ac = (Z.T * wc) @ Z
            Ac.flat[:: r + 1] += lam
            Lc, low = cho_factor(Ac, lower=True, check_finite=False)
            # q_i = ||L_c^{-1} z_i||^2
            S = cho_solve((Lc, low), Z.T, check_finite=False)
            q = np.maximum(0.0, np.einsum("rn,rn->n", Z.T, S))
            h = np.minimum(1.0 - 1e-12, wc * q)
            yc = (y == c).astype(np.float64)
            loo_eta[:, c] = eta[:, c] + (q / (1.0 - h)) * (prob[:, c] - yc)
        z_loo[:, idx, :] = loo_eta

        # Map theta back to [b_c, w_c] in unscaled feature space
        W_aug = theta.T @ V  # (K, d+1)
        head = np.empty((K, d + 1), dtype=np.float64)
        head[:, 0] = W_aug[:, 0] / math.sqrt(bias_scale)
        head[:, 1:] = W_aug[:, 1:] / scale
        heads.append(head)

    return heads, z_loo


@dataclass
class TriStackConfig:
    """Minimal structural settings (zero consolidation magic thresholds)."""

    num_classes: int = 2
    cos_threshold: float = 0.25
    max_slots: int = 8
    slot_capacity: int = 400
    global_capacity: int = 3200
    centroid_lr: float = 0.05
    ema_window: int = 3
    ema_alpha: float = 0.5
    lambda_path: Tuple[float, ...] = LAMBDA_PATH
    bias_scale: float = BIAS_SCALE


@dataclass
class TriStackDecision:
    pred: int
    probs: np.ndarray
    logits: np.ndarray
    slot_id: int
    cos_sim: float
    spawned_new_slot: bool
    simplex_weights: Tuple[float, float, float]  # (w_static, w_share, w_spec)
    route_us: float


@dataclass
class _TriSlot:
    slot_id: int
    centroid: np.ndarray
    ids: Deque[int]
    count: int = 0
    head: Optional[np.ndarray] = None
    simplex: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    last_kkt_gap: float = 0.0
    last_ms: float = 0.0
    scene_counts: Dict[str, int] = field(default_factory=dict)


class TriStackSkillBank:
    """Unified K >= 2 Zero-Hyperparameter Three-Way Proper Convex LOO Skill Bank.

    Supports both binary (K=2) and multi-class/multi-action (K > 2) decision heads over
    frozen foundation-model embeddings with zero extra per-slot feature storage.
    """

    def __init__(
        self,
        dim: int,
        config: Optional[TriStackConfig] = None,
        mu: Optional[np.ndarray] = None,
        sd: Optional[np.ndarray] = None,
        warmup_rms: Optional[float] = None,
    ) -> None:
        self.dim = int(dim)
        self.cfg = config or TriStackConfig()
        assert self.cfg.num_classes >= 2, "num_classes must be >= 2"
        self.K = int(self.cfg.num_classes)
        self.mu = np.zeros(self.dim, dtype=np.float64) if mu is None else np.asarray(mu, dtype=np.float64).copy()
        self.sd = np.ones(self.dim, dtype=np.float64) if sd is None else np.maximum(np.asarray(sd, dtype=np.float64), 1e-6)
        self.warmup_rms = float(warmup_rms) if warmup_rms is not None else math.sqrt(float(self.dim))
        assert math.isfinite(self.warmup_rms) and self.warmup_rms > 0.0

        self._global_milestones, self._global_last_ms = _geometric_milestones(self.cfg.global_capacity)
        self._global_periodic = max(25, self.cfg.global_capacity // 8)
        self._slot_milestones, self._slot_last_ms = _geometric_milestones(self.cfg.slot_capacity)
        self._slot_periodic = max(25, self.cfg.slot_capacity // 4)

        # Single-copy shared replay store
        self._store_x: List[np.ndarray] = []
        self._store_z0: List[np.ndarray] = []
        self._store_y: List[int] = []
        self._store_offset: int = 0

        # Router state (ema_window=0 disables temporal smoothing for interleaved/shuffled streams)
        self._ema_buf: Deque[np.ndarray] = deque(maxlen=max(0, int(self.cfg.ema_window)))
        self._slots: List[_TriSlot] = []

        # Level-1 global proper head & its unbiased LOO logits
        self.global_head: Optional[np.ndarray] = None
        self._global_loo: Optional[np.ndarray] = None
        self._global_fit_end: int = 0  # exclusive global sample id covered by _global_loo
        self._global_fit_start: int = 0
        self.global_gamma: float = 0.0
        self.total_steps: int = 0

    @classmethod
    def fit_warmup_stats(cls, X_warmup: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """Compute leakage-free warmup (mu, sd, rms) from warmup training embeddings only."""
        X = np.asarray(X_warmup, dtype=np.float64)
        mu = X.mean(axis=0)
        sd = np.maximum(X.std(axis=0), 1e-6)
        std_x = (X - mu) / sd
        rms = float(np.sqrt(np.mean(np.sum(std_x * std_x, axis=1))))
        return mu, sd, max(rms, 1e-6)

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64).ravel() - self.mu) / self.sd

    def _route_signature(self, x_std: np.ndarray) -> np.ndarray:
        xn = _unit_norm(x_std)
        if self.cfg.ema_window <= 0 or not self._ema_buf:
            return xn
        # Recursive EMA identical to S17/S20b
        ema = self._ema_buf[0]
        for prev in list(self._ema_buf)[1:]:
            ema = (1.0 - self.cfg.ema_alpha) * ema + self.cfg.ema_alpha * prev
        return _unit_norm(0.75 * ema + 0.25 * xn)

    def _format_z0(self, z0: Any) -> np.ndarray:
        if self.K == 2 and np.ndim(z0) == 0:
            return np.array([float(z0)], dtype=np.float64)
        arr = np.asarray(z0, dtype=np.float64).ravel()
        if self.K == 2 and arr.size == 2:
            return np.array([float(arr[1] - arr[0])], dtype=np.float64)
        if self.K == 2 and arr.size == 1:
            return arr.copy()
        assert arr.size == self.K, f"Expected z0 of length {self.K}, got {arr.size}"
        return arr.copy()

    def _apply_head(self, x_std: np.ndarray, z0_vec: np.ndarray, head: Optional[np.ndarray]) -> np.ndarray:
        if head is None:
            return z0_vec.copy()
        if self.K == 2:
            return np.array([float((z0_vec[0] + float(x_std @ head[1:])) + head[0])], dtype=np.float64)
        return (z0_vec + head[:, 1:] @ x_std) + head[:, 0]

    def predict(self, x: np.ndarray, z0: Any) -> TriStackDecision:
        """Strictly causal prediction BEFORE observing feedback."""
        t0 = time.perf_counter()
        x_std = self._standardize(x)
        z0_vec = self._format_z0(z0)
        sig = self._route_signature(x_std)

        spawned = False
        if not self._slots:
            slot = _TriSlot(slot_id=0, centroid=sig.copy(), ids=deque(maxlen=self.cfg.slot_capacity))
            self._slots.append(slot)
            cos_sim = 1.0
            spawned = True
        else:
            sims = [float(sig @ s.centroid) for s in self._slots]
            best = int(np.argmax(sims))
            cos_sim = sims[best]
            if cos_sim < self.cfg.cos_threshold and len(self._slots) < self.cfg.max_slots:
                slot = _TriSlot(slot_id=len(self._slots), centroid=sig.copy(), ids=deque(maxlen=self.cfg.slot_capacity))
                self._slots.append(slot)
                spawned = True
            else:
                slot = self._slots[best]

        # Before a slot reaches its first cadence update (slot.head is None & count < 4), use live global head
        if slot.head is not None:
            logits = self._apply_head(x_std, z0_vec, slot.head)
            w_tri = slot.simplex
        elif slot.count < 4 and self.global_head is not None:
            logits = self._apply_head(x_std, z0_vec, self.global_head)
            w_tri = (1.0 - self.global_gamma, self.global_gamma, 0.0)
        else:
            logits = z0_vec.copy()
            w_tri = (1.0, 0.0, 0.0)

        if self.K == 2:
            p1 = float(expit(logits[0]))
            probs = np.array([1.0 - p1, p1], dtype=np.float64)
            pred = int(logits[0] > 0.0)
        else:
            probs = softmax(logits)
            pred = int(np.argmax(logits))

        route_us = (time.perf_counter() - t0) * 1e6
        return TriStackDecision(
            pred=pred,
            probs=probs,
            logits=logits,
            slot_id=slot.slot_id,
            cos_sim=cos_sim,
            spawned_new_slot=spawned,
            simplex_weights=w_tri,
            route_us=route_us,
        )

    def _fit_global(self) -> None:
        n = len(self._store_y)
        if n < 4:
            return
        y = np.asarray(self._store_y, dtype=np.int64)
        X_std = np.stack(self._store_x, axis=0)
        X_norm = X_std / self.warmup_rms
        if self.K == 2:
            if np.unique(y).size < 2:
                return
            off = np.array([z[0] for z in self._store_z0], dtype=np.float64)
            heads, z_cand = fit_binary_ridge_loo(X_norm, off, y, self.warmup_rms, self.cfg.lambda_path, self.cfg.bias_scale)
            Z_all = np.column_stack((off, z_cand))
            w_star, _ = solve_convex_simplex_ce(Z_all, y)
            gamma = float(1.0 - w_star[0])
            self.global_gamma = gamma
            self.global_head = None if gamma <= 1e-6 else sum(w_star[m + 1] * heads[m] for m in range(len(heads)))
            self._global_loo = (Z_all @ w_star).copy()
        else:
            off = np.stack(self._store_z0, axis=0)
            heads, z_cand = fit_multiclass_ridge_loo(X_norm, off, y, self.warmup_rms, self.K, self.cfg.lambda_path, self.cfg.bias_scale)
            Z_all = np.concatenate((off[:, None, :], z_cand), axis=1)  # (n, 1+M, K)
            w_star, _ = solve_convex_simplex_ce(Z_all, y)
            gamma = float(1.0 - w_star[0])
            self.global_gamma = gamma
            self.global_head = None if gamma <= 1e-6 else sum(w_star[m + 1] * heads[m] for m in range(len(heads)))
            self._global_loo = np.tensordot(Z_all, w_star, axes=([1], [0]))

        self._global_fit_start = self._store_offset
        self._global_fit_end = self._store_offset + n

    def _fit_slot(self, slot: _TriSlot) -> None:
        t0 = time.perf_counter()
        # Keep only integer indices still present in the shared store
        valid_ids = [gid for gid in slot.ids if self._store_offset <= gid < self._store_offset + len(self._store_y)]
        n = len(valid_ids)
        if n < 4:
            return
        local_pos = [gid - self._store_offset for gid in valid_ids]
        y = np.array([self._store_y[p] for p in local_pos], dtype=np.int64)
        X_std = np.stack([self._store_x[p] for p in local_pos], axis=0)
        X_norm = X_std / self.warmup_rms
        has_global = self.global_head is not None
        allow = np.ones(2 + len(self.cfg.lambda_path), dtype=bool)
        if not has_global:
            allow[1] = False

        if self.K == 2:
            if np.unique(y).size < 2:
                return
            off = np.array([self._store_z0[p][0] for p in local_pos], dtype=np.float64)
            # Column 1: unbiased global LOO logit for seen samples, strictly out-of-sample for newer samples
            g_col = off.copy()
            if has_global:
                for i, (gid, p_idx) in enumerate(zip(valid_ids, local_pos)):
                    if self._global_loo is not None and self._global_fit_start <= gid < self._global_fit_end:
                        g_col[i] = float(self._global_loo[gid - self._global_fit_start])
                    else:
                        g_col[i] = float((off[i] + float(X_std[i] @ self.global_head[1:])) + self.global_head[0])
            heads, z_cand = fit_binary_ridge_loo(X_norm, off, y, self.warmup_rms, self.cfg.lambda_path, self.cfg.bias_scale)
            Z_stack = np.column_stack((off, g_col, z_cand))  # (n, 10)
            w_star, kkt = solve_convex_simplex_ce(Z_stack, y, allow_mask=allow)
        else:
            off = np.stack([self._store_z0[p] for p in local_pos], axis=0)  # (n, K)
            g_col = off.copy()
            if has_global:
                for i, (gid, p_idx) in enumerate(zip(valid_ids, local_pos)):
                    if self._global_loo is not None and self._global_fit_start <= gid < self._global_fit_end:
                        g_col[i] = self._global_loo[gid - self._global_fit_start]
                    else:
                        g_col[i] = self._apply_head(X_std[i], off[i], self.global_head)
            heads, z_cand = fit_multiclass_ridge_loo(X_norm, off, y, self.warmup_rms, self.K, self.cfg.lambda_path, self.cfg.bias_scale)
            Z_stack = np.concatenate((off[:, None, :], g_col[:, None, :], z_cand), axis=1)  # (n, 10, K)
            w_star, kkt = solve_convex_simplex_ce(Z_stack, y, allow_mask=allow)

        w_static = float(w_star[0])
        w_share = float(w_star[1])
        w_spec = float(np.sum(w_star[2:]))
        slot.simplex = (w_static, w_share, w_spec)
        slot.last_kkt_gap = kkt

        if w_share + w_spec <= 1e-6:
            slot.head = None
        else:
            collapsed = np.zeros_like(heads[0])
            if has_global and w_share > 0.0:
                collapsed = collapsed + w_share * self.global_head
            for m, h_m in enumerate(heads):
                if w_star[2 + m] > 0.0:
                    collapsed = collapsed + w_star[2 + m] * h_m
            slot.head = collapsed
        slot.last_ms = (time.perf_counter() - t0) * 1e3

    def observe_feedback(
        self,
        x: np.ndarray,
        z0: Any,
        y: int,
        slot_id: int,
        scene_tag: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Atomically validate inputs, record single-copy feedback, and run due geometric updates."""
        y_int = int(y)
        if not (0 <= y_int < self.K):
            raise ValueError(f"Label y must be in [0, {self.K - 1}], got {y!r}")
        if not (0 <= int(slot_id) < len(self._slots)):
            raise ValueError(f"Invalid slot_id={slot_id!r}; have {len(self._slots)} slots")

        x_std = self._standardize(x)
        z0_vec = self._format_z0(z0)
        if not (np.all(np.isfinite(x_std)) and np.all(np.isfinite(z0_vec))):
            raise ValueError("Non-finite feature or base logit passed to observe_feedback.")

        # Update router centroid & EMA buffer
        sig = self._route_signature(x_std)
        slot = self._slots[int(slot_id)]
        slot.centroid = _unit_norm((1.0 - self.cfg.centroid_lr) * slot.centroid + self.cfg.centroid_lr * sig)
        if self.cfg.ema_window > 0:
            self._ema_buf.append(_unit_norm(x_std))
        if scene_tag is not None:
            slot.scene_counts[scene_tag] = slot.scene_counts.get(scene_tag, 0) + 1

        # Append once to single-copy shared replay store (ring-capped)
        gid = self._store_offset + len(self._store_y)
        self._store_x.append(x_std.copy())
        self._store_z0.append(z0_vec.copy())
        self._store_y.append(y_int)
        if len(self._store_y) > self.cfg.global_capacity:
            self._store_x.pop(0)
            self._store_z0.pop(0)
            self._store_y.pop(0)
            self._store_offset += 1

        # Slot stores ONLY integer index (0 extra slot feature bytes)
        slot.ids.append(gid)
        slot.count += 1
        self.total_steps += 1

        updated_global = False
        updated_slot = False
        if is_cadence_due(self.total_steps, self._global_milestones, self._global_last_ms, self._global_periodic):
            self._fit_global()
            updated_global = True
        if is_cadence_due(slot.count, self._slot_milestones, self._slot_last_ms, self._slot_periodic):
            self._fit_slot(slot)
            updated_slot = True

        return {
            "global_updated": updated_global,
            "slot_updated": updated_slot,
            "slot_simplex": slot.simplex,
            "slot_kkt_gap": slot.last_kkt_gap,
            "extra_slot_embedding_bytes": self.extra_slot_embedding_bytes(),
        }

    def extra_slot_embedding_bytes(self) -> int:
        return sum(getattr(item, "nbytes", 0) for s in self._slots for item in s.ids)

    def export_state(self) -> Dict[str, Any]:
        return {
            "num_classes": self.K,
            "dim": self.dim,
            "total_steps": self.total_steps,
            "store_len": len(self._store_y),
            "extra_slot_embedding_bytes": self.extra_slot_embedding_bytes(),
            "global_active": self.global_head is not None,
            "global_gamma": round(self.global_gamma, 4),
            "slots": [
                {
                    "slot_id": s.slot_id,
                    "count": s.count,
                    "active": s.head is not None,
                    "simplex": [round(v, 4) for v in s.simplex],
                    "last_kkt_gap": s.last_kkt_gap,
                    "last_ms": round(s.last_ms, 2),
                    "scenes": dict(s.scene_counts),
                }
                for s in self._slots
            ],
        }
