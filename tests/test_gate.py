"""Unit tests verifying causality, zero extra embedding storage, and numerical accuracy."""
from __future__ import annotations

import unittest
import numpy as np

from hvg_skill_gate import GateConfig, HierarchicalSkillGate
from hvg_skill_gate.phase_theory import cluster_purity, conditional_ridge_excess_risk


class TestHVGSkillGate(unittest.TestCase):
    def test_zero_extra_storage_and_causality(self) -> None:
        rng = np.random.default_rng(42)
        d = 64
        cfg = GateConfig(n_min=16, min_class=4, milestones=(16, 28, 40), milestone_step=16)
        gate_a = HierarchicalSkillGate(dim=d, config=cfg)
        gate_b = HierarchicalSkillGate(dim=d, config=cfg)

        X = rng.normal(0.0, 1.0, size=(80, d))
        w_true = rng.normal(0.0, 1.0, size=d)
        w_true /= np.linalg.norm(w_true)
        z0 = 0.2 * (X @ w_true)
        y_a = ((X @ w_true + rng.normal(0, 0.3, size=80)) > 0).astype(int)
        y_b = y_a.copy()
        y_b[40:] = 1 - y_b[40:]  # Flip future labels after midpoint

        preds_a, preds_b = [], []
        for t in range(80):
            da = gate_a.predict(X[t], float(z0[t]))
            db = gate_b.predict(X[t], float(z0[t]))
            if t <= 40:
                preds_a.append((da.score, da.slot_id, da.trigger))
                preds_b.append((db.score, db.slot_id, db.trigger))
            gate_a.observe_feedback(X[t], float(z0[t]), int(y_a[t]), da.slot_id)
            gate_b.observe_feedback(X[t], float(z0[t]), int(y_b[t]), db.slot_id)

        # Strict causality: flipping future labels [40:] cannot affect any decision <= 40
        self.assertEqual(preds_a, preds_b)
        # Zero extra embedding bytes per slot
        state = gate_a.export_state()
        self.assertEqual(state["extra_slot_embedding_bytes"], 0)
        self.assertGreater(state["shared_store_size"], 0)

    def test_purity_permutation_invariance(self) -> None:
        regimes = np.array([0, 0, 0, 1, 1, 1])
        slots_swapped = np.array([1, 1, 1, 0, 0, 0])
        self.assertAlmostEqual(cluster_purity(regimes, slots_swapped), 1.0)

    def test_ridge_phase_proxy(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.normal(0.0, 1.0, size=(120, 16))
        regimes = np.repeat(np.arange(2), 60)
        u_shared = np.ones((2, 16)) * 0.25
        res = conditional_ridge_excess_risk(X, regimes, regimes, u_shared)
        # Under pure shared shift (theta=0), global and hierarchical beat isolated flat
        self.assertLess(res["global"], res["flat"])
        self.assertLess(res["hierarchical"], res["flat"])


if __name__ == "__main__":
    unittest.main()
