"""Unit & regression tests verifying causality, S20b/S17 parity, atomicity, and immutability."""
from __future__ import annotations

import unittest
import numpy as np

from hvg_skill_gate import GateConfig, HierarchicalSkillGate
from hvg_skill_gate.gate import _calibrate_bias_bounded_conformal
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
        y_b[40:] = 1 - y_b[40:]

        preds_a, preds_b = [], []
        for t in range(80):
            da = gate_a.predict(X[t], float(z0[t]))
            db = gate_b.predict(X[t], float(z0[t]))
            if t <= 40:
                preds_a.append((da.score, da.slot_id, da.trigger))
                preds_b.append((db.score, db.slot_id, db.trigger))
            gate_a.observe_feedback(X[t], float(z0[t]), int(y_a[t]), da.slot_id)
            gate_b.observe_feedback(X[t], float(z0[t]), int(y_b[t]), db.slot_id)

        self.assertEqual(preds_a, preds_b)
        state = gate_a.export_state()
        self.assertEqual(state["extra_slot_embedding_bytes"], 0)
        self.assertGreater(state["shared_store_size"], 0)

    def test_s20b_calibration_boundary_parity(self) -> None:
        # Audit counterexample 1: 10 negatives at score 1.0, raw_b=0 -> 0/10 FP (exact S20b min(a*b, -q))
        neg = np.ones(10, dtype=np.float64)
        b_cal = _calibrate_bias_bounded_conformal(neg, 0.0, target_fpr=0.15, anchor_neg=10, use_conformal_plus_one=True)
        self.assertAlmostEqual(b_cal, -1.0, places=12)
        self.assertEqual(int(np.sum(neg + b_cal > 0.0)), 0)

    def test_s20b_promotion_parity(self) -> None:
        # Audit counterexample 2: 24 alternating labels, z0=1, x=(2y-1, 0) -> matches S20b promoted head
        cfg = GateConfig(target_fpr=0.15, guard_fpr=0.17)
        g = HierarchicalSkillGate(2, cfg)
        y = np.arange(24) % 2
        z = np.ones(24, dtype=np.float64)
        x = np.column_stack((2 * y - 1, np.zeros(24)))
        ok, gamma, b_final, w_final, _, reason = g._consolidate_gate(x, z, y, True, True)
        self.assertTrue(ok)
        self.assertEqual(reason, "promoted")
        self.assertAlmostEqual(gamma, 0.5)
        self.assertAlmostEqual(b_final, -0.9755466, places=5)
        self.assertAlmostEqual(w_final[0], 0.0244534, places=5)
        self.assertAlmostEqual(w_final[1], 0.0, places=10)

    def test_s17_recursive_router_parity(self) -> None:
        # Audit router counterexample: [v, -v, v] -> [0, 0, 0] matching S17 recursive EMA
        g = HierarchicalSkillGate(2)
        v = np.array([1.0, 0.0])
        seq = [g.predict(vec, 0.0).slot_id for vec in (v, -v, v)]
        self.assertEqual(seq, [0, 0, 0])

    def test_atomic_feedback_and_snapshot_immutability(self) -> None:
        g = HierarchicalSkillGate(2)
        x = np.array([1.0, 0.0], dtype=np.float64)
        dec = g.predict(x, 0.0)
        g.observe_feedback(x, 0.0, 1, dec.slot_id)
        # Mutating caller array must NOT mutate stored experience
        x[:] = [3.0, 4.0]
        self.assertTrue(np.allclose(g._store_x[0], [1.0, 0.0]))
        # Invalid slot_id (-1 or 999) must fail atomically without mutating global store
        for bad_slot in (-1, 999):
            with self.assertRaises(IndexError):
                g.observe_feedback(np.array([0.0, 1.0]), 0.0, 0, bad_slot)
        self.assertEqual(g.export_state()["shared_store_size"], 1)
        self.assertEqual(g.global_seen, 1)

    def test_purity_permutation_invariance(self) -> None:
        regimes = np.array([0, 0, 0, 1, 1, 1])
        slots_swapped = np.array([1, 1, 1, 0, 0, 0])
        self.assertAlmostEqual(cluster_purity(regimes, slots_swapped), 1.0)

    def test_ridge_phase_proxy_and_magnitude_counterexample(self) -> None:
        # Audit magnitude counterexample: 0 angular conflict (u1=[1], u2=[3]) still allows Flat/Hier < Global
        X = np.array([[-1.0], [1.0], [-1.0], [1.0]])
        regimes = np.array([0, 0, 1, 1])
        res = conditional_ridge_excess_risk(X, regimes, regimes, np.array([[1.0], [3.0]]))
        self.assertLess(res["flat"], res["global"])
        self.assertLess(res["hierarchical"], res["flat"])


if __name__ == "__main__":
    unittest.main()
