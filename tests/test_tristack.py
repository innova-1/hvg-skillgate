"""Unit tests verifying TriStackSkillBank (K >= 2) mathematical & systems invariants."""
import unittest
import numpy as np
from scipy.special import expit, softmax

from hvg_skill_gate import TriStackConfig, TriStackSkillBank
from hvg_skill_gate.tristack import (
    BIAS_SCALE,
    _geometric_milestones,
    fit_binary_ridge_loo,
    fit_multiclass_ridge_loo,
    is_cadence_due,
    solve_convex_simplex_ce,
)


class TestTriStackSkillBank(unittest.TestCase):
    def test_binary_loo_matches_bruteforce_refit(self):
        rng = np.random.default_rng(1227)
        n, d = 48, 8
        X = rng.normal(size=(n, d))
        scale = float(np.sqrt(np.mean(np.sum(X * X, axis=1))))
        Xn = X / scale
        off = rng.normal(scale=0.5, size=n)
        y = rng.binomial(1, expit(off + Xn[:, 0] * 1.5))

        heads, z_loo = fit_binary_ridge_loo(Xn, off, y, scale, lam_path=(3.0,))
        approx = z_loo[:, 0]

        brute = np.zeros(n)
        for i in range(n):
            mask = np.arange(n) != i
            h_i, _ = fit_binary_ridge_loo(Xn[mask], off[mask], y[mask], scale, lam_path=(3.0,))
            brute[i] = off[i] + float(X[i] @ h_i[0][1:]) + h_i[0][0]

        corr = float(np.corrcoef(approx, brute)[0, 1])
        self.assertGreater(corr, 0.999)
        self.assertLess(float(np.max(np.abs(approx - brute))), 0.08)

    def test_multiclass_loo_matches_bruteforce_refit_k4(self):
        rng = np.random.default_rng(2026)
        n, d, K = 52, 6, 4
        X = rng.normal(size=(n, d))
        scale = float(np.sqrt(np.mean(np.sum(X * X, axis=1))))
        Xn = X / scale
        off = rng.normal(scale=0.3, size=(n, K))
        W_true = rng.normal(scale=1.2, size=(K, d))
        probs = softmax(off + Xn @ W_true.T, axis=1)
        y = np.array([rng.choice(K, p=p) for p in probs], dtype=np.int64)

        heads, z_loo = fit_multiclass_ridge_loo(Xn, off, y, scale, K, lam_path=(3.0,))
        approx = z_loo[:, 0, :]

        brute = np.zeros((n, K))
        for i in range(n):
            mask = np.arange(n) != i
            h_i, _ = fit_multiclass_ridge_loo(Xn[mask], off[mask], y[mask], scale, K, lam_path=(3.0,))
            brute[i] = off[i] + h_i[0][:, 1:] @ X[i] + h_i[0][:, 0]

        corr = float(np.corrcoef(approx.ravel(), brute.ravel())[0, 1])
        self.assertGreater(corr, 0.999)
        self.assertLess(float(np.max(np.abs(approx - brute))), 0.12)

    def test_convex_simplex_kkt_optimality(self):
        rng = np.random.default_rng(7)
        # Binary K=2
        Z2 = rng.normal(size=(60, 10))
        y2 = rng.integers(0, 2, size=60)
        w2, kkt2 = solve_convex_simplex_ce(Z2, y2)
        self.assertAlmostEqual(float(w2.sum()), 1.0, places=9)
        self.assertTrue(np.all(w2 >= -1e-12))
        self.assertLess(kkt2, 1e-6)

        # Multi-class K=8
        Z8 = rng.normal(size=(64, 10, 8))
        y8 = rng.integers(0, 8, size=64)
        w8, kkt8 = solve_convex_simplex_ce(Z8, y8)
        self.assertAlmostEqual(float(w8.sum()), 1.0, places=9)
        self.assertTrue(np.all(w8 >= -1e-12))
        self.assertLess(kkt8, 1e-6)

    def test_novel_class_onboarding_and_zero_extra_bytes(self):
        rng = np.random.default_rng(42)
        d, K = 24, 6
        # Warmup sees classes 0, 1, 2; unseen cluster introduces novel classes 3, 4, 5!
        c_known = np.zeros(d); c_known[0] = 6.0
        c_unseen = np.zeros(d); c_unseen[12] = 6.0
        X_warm = c_known + rng.normal(scale=0.5, size=(60, d))
        mu, sd, rms = TriStackSkillBank.fit_warmup_stats(X_warm)

        bank = TriStackSkillBank(
            dim=d,
            config=TriStackConfig(num_classes=K, cos_threshold=0.25, max_slots=4),
            mu=mu,
            sd=sd,
            warmup_rms=rms,
        )

        # Stream 40 known-cluster examples (classes 0..2), then 50 unseen-cluster examples (classes 3..5)
        W_unseen = np.zeros((K, d))
        W_unseen[3, 13] = 3.0
        W_unseen[4, 14] = 3.0
        W_unseen[5, 15] = 3.0
        z0_known_bias = np.array([1.0, 1.0, 1.0, -4.0, -4.0, -4.0])  # static head ignores unseen classes!

        for step in range(40):
            x = c_known + rng.normal(scale=0.5, size=d)
            y = int(step % 3)
            z0 = z0_known_bias.copy()
            z0[y] += 2.0
            dec = bank.predict(x, z0)
            info = bank.observe_feedback(x, z0, y, dec.slot_id, scene_tag="known")
            self.assertEqual(info["extra_slot_embedding_bytes"], 0)

        unseen_correct_late = 0
        for step in range(60):
            y = 3 + int(step % 3)
            x = c_unseen + rng.normal(scale=0.35, size=d)
            x[13 + (y - 3)] += 2.5
            dec = bank.predict(x, z0_known_bias)
            if step >= 30 and dec.pred == y:
                unseen_correct_late += 1
            info = bank.observe_feedback(x, z0_known_bias, y, dec.slot_id, scene_tag="unseen")
            self.assertEqual(info["extra_slot_embedding_bytes"], 0)

        state = bank.export_state()
        self.assertGreaterEqual(len(state["slots"]), 2)
        self.assertEqual(state["extra_slot_embedding_bytes"], 0)
        # Unseen novel-class late accuracy should jump far above static 0%
        self.assertGreaterEqual(unseen_correct_late / 30.0, 0.85)
        # Unseen slot should automatically allocate high specialization weight
        unseen_slot = max(state["slots"], key=lambda s: s["scenes"].get("unseen", 0))
        self.assertGreater(unseen_slot["simplex"][2], 0.50)

    def test_atomic_validation_rejects_bad_label_or_slot(self):
        bank = TriStackSkillBank(dim=4, config=TriStackConfig(num_classes=4))
        x = np.ones(4)
        z0 = np.zeros(4)
        dec = bank.predict(x, z0)
        with self.assertRaises(ValueError):
            bank.observe_feedback(x, z0, y=4, slot_id=dec.slot_id)
        with self.assertRaises(ValueError):
            bank.observe_feedback(x, z0, y=1, slot_id=99)
        self.assertEqual(bank.total_steps, 0)
        self.assertEqual(len(bank._store_y), 0)

    def test_long_horizon_cadence_continues_past_2216_and_no_ema(self):
        # Regression test for audit finding: updates must NOT freeze after step 2216!
        ms, last_ms = _geometric_milestones(3200)
        self.assertEqual(last_ms, 2216)
        self.assertTrue(is_cadence_due(2216, ms, last_ms, 400))
        self.assertTrue(is_cadence_due(2616, ms, last_ms, 400))
        self.assertTrue(is_cadence_due(3416, ms, last_ms, 400))
        self.assertFalse(is_cadence_due(2217, ms, last_ms, 400))

        # End-to-end ring-buffer + periodic update past global_capacity with ema_window=0 (NoEMA)
        rng = np.random.default_rng(99)
        bank = TriStackSkillBank(
            dim=6,
            config=TriStackConfig(num_classes=2, global_capacity=30, slot_capacity=20, ema_window=0),
        )
        updates_after_cap = 0
        for step in range(1, 90):
            x = rng.normal(size=6)
            y = int(x[0] > 0.0)
            dec = bank.predict(x, 0.0)
            info = bank.observe_feedback(x, 0.0, y, dec.slot_id)
            if step > 30 and (info["global_updated"] or info["slot_updated"]):
                updates_after_cap += 1
        self.assertGreater(updates_after_cap, 0)
        self.assertEqual(len(bank._ema_buf), 0)
        self.assertEqual(bank.extra_slot_embedding_bytes(), 0)


if __name__ == "__main__":
    unittest.main()
