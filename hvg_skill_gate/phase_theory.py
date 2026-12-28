"""Explanatory Conditional Ridge Excess-Risk Model & Controlled Phase-Transition Demo.

Run directly on CPU (<5 seconds, zero external data required):
    python -m hvg_skill_gate.phase_theory
"""
from __future__ import annotations

import numpy as np


def conditional_ridge_excess_risk(
    X: np.ndarray,
    regimes: np.ndarray,
    slots: np.ndarray,
    u_true: np.ndarray,
    lam_w: float = 10.0,
    sigma_eps: float = 0.5,
    sigma_x: float = 1.0,
) -> dict[str, float]:
    """Exact conditional excess MSE (Proposition 1) for Global (G), Flat (F), and Hierarchical (H)."""
    n, d = X.shape
    n_regimes = u_true.shape[0]
    n_slots = int(slots.max()) + 1
    f = np.einsum("ij,ij->i", X, u_true[regimes])

    # Global ridge operator G = (X^T X + lam * n I)^{-1} X^T
    G = np.linalg.solve(X.T @ X + lam_w * n * np.eye(d), X.T)
    XG = X @ G

    risks = {"global": 0.0, "flat": 0.0, "hierarchical": 0.0}
    for k in range(n_slots):
        idx = np.where(slots == k)[0]
        if len(idx) == 0:
            continue
        Xk = X[idx]
        Ak_sub = np.linalg.solve(Xk.T @ Xk + lam_w * len(idx) * np.eye(d), Xk.T)
        Fk = np.zeros((d, n))
        Fk[:, idx] = Ak_sub
        Hk = G + Fk @ (np.eye(n) - XG)

        for r in range(n_regimes):
            q_rk = float(np.sum((regimes == r) & (slots == k))) / n
            if q_rk == 0.0:
                continue
            ur = u_true[r]
            for name, M in (("global", G), ("flat", Fk), ("hierarchical", Hk)):
                bias_sq = float(np.sum((M @ f - ur) ** 2))
                var = float((sigma_eps ** 2) * np.sum(M ** 2))
                risks[name] += q_rk * (sigma_x ** 2) * (bias_sq + var)
    return risks


def cluster_purity(regimes: np.ndarray, slots: np.ndarray) -> float:
    """Permutation-invariant unsupervised cluster purity: sum_k max_r q_{rk}."""
    n = len(regimes)
    total = 0
    for k in np.unique(slots):
        r_vals = regimes[slots == k]
        _, counts = np.unique(r_vals, return_counts=True)
        total += int(counts.max())
    return total / max(1, n)


def demo_phase_sweep() -> None:
    rng = np.random.default_rng(1227)
    n, d, r_cnt = 400, 32, 4
    X = rng.normal(0.0, 1.0, size=(n, d))
    regimes = np.repeat(np.arange(r_cnt), n // r_cnt)

    print("Theta | Purity | Global MSE | Flat MSE | Hier MSE | Best")
    print("-" * 60)
    for theta_deg in (0, 60, 120):
        th = np.deg2rad(theta_deg)
        c, t = np.cos(th / 2.0), np.sin(th / 2.0)
        u_true = np.zeros((r_cnt, d))
        u_true[0, :4] = [c * c, c * t, t, 0.0]
        u_true[1, :4] = [c * c, c * t, -t, 0.0]
        u_true[2, :4] = [c * c, -c * t, 0.0, t]
        u_true[3, :4] = [c * c, -c * t, 0.0, -t]
        for p in (0.40, 0.95):
            slots = regimes.copy()
            flip = rng.random(n) > p
            slots[flip] = rng.integers(0, r_cnt, size=int(flip.sum()))
            res = conditional_ridge_excess_risk(X, regimes, slots, u_true)
            best = min(res, key=res.get)
            print(
                f"{theta_deg:4d}° | {cluster_purity(regimes, slots):6.2f} | "
                f"{res['global']:10.4f} | {res['flat']:8.4f} | {res['hierarchical']:8.4f} | {best}"
            )


if __name__ == "__main__":
    demo_phase_sweep()
