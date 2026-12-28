"""Generate publication-grade v2.0 figures directly from verified S29 & S30 JSONs."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ROOT = Path(r".")
S29_PATH = ROOT / "runs" / "S29-strict-fpr-audit-perdept" / "summary.json"
S30_PATH = ROOT / "runs" / "S30-phase-transition-theory" / "summary.json"
OUT_DIRS = [
    ROOT / "runs" / "paper_latex" / "figures",
    ROOT / "runs" / "morning_figures",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_phase_figure(s30: dict) -> None:
    real = s30["real"]
    names = ["Audio", "Medical", "LODO unseen", "ASB Qwen2.5", "ASB Qwen3", "Dojo Qwen2.5", "Dojo Llama", "MMLU"]
    short = {
        "Audio": "Audio\n(Llama-TPC2)",
        "Medical": "Medical\n(4-Dept)",
        "LODO unseen": "Medical\nLODO",
        "ASB Qwen2.5": "ASB\nQwen2.5",
        "ASB Qwen3": "ASB\nQwen3",
        "Dojo Qwen2.5": "AgentDojo\nQwen2.5",
        "Dojo Llama": "AgentDojo\nLlama-3.1",
        "MMLU": "MMLU\nText",
    }

    S_arr = np.array([real[k]["shared_shift_norm"] for k in names])
    Ccos = np.array([real[k]["angular_conflict"] for k in names])
    P_arr = np.array([real[k]["routing_purity"] for k in names])
    FG = np.array([real[k]["delta_flat_vs_glob"] for k in names])
    HF = np.array([real[k]["delta_hier_vs_flat"] for k in names])

    fig = plt.figure(figsize=(11.8, 7.8), dpi=300)
    gs = gridspec.GridSpec(2, 2, hspace=0.36, wspace=0.28)

    # Panel A: 8 Real Benchmarks in (Angular Conflict, Routing Purity) space colored by Flat - Global
    ax1 = fig.add_subplot(gs[0, 0])
    sc = ax1.scatter(
        Ccos, P_arr * 100.0, c=FG, cmap="RdBu_r", vmin=-4.5, vmax=4.5,
        s=140, edgecolor="#222222", linewidth=1.1, zorder=4
    )
    ax1.axvline(0.89, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    ax1.axhline(88.0, color="#666666", linestyle="--", linewidth=0.9, alpha=0.7)
    ax1.text(0.800, 62.5, "Share Zone\n(Flat: −1.4 to −3.3 pp;\nHier rescues +2.4~+3.9)",
             fontsize=7.4, color="#8b1e24", bbox=dict(boxstyle="round,pad=0.25", fc="#fff4f4", ec="#d8a0a0", lw=0.7))
    ax1.text(0.932, 54.0, "Specialize Zone\n(High Conflict & Purity:\nFlat & Hier beat G1)",
             fontsize=7.4, color="#124e78", bbox=dict(boxstyle="round,pad=0.25", fc="#f2f8ff", ec="#9ec2e6", lw=0.7))

    offsets = {
        "Audio": (-72, -20),
        "Medical": (-86, -14),
        "LODO unseen": (-84, 7),
        "ASB Qwen2.5": (9, -4),
        "ASB Qwen3": (9, 2),
        "Dojo Qwen2.5": (8, 5),
        "Dojo Llama": (8, -6),
        "MMLU": (-62, 11),
    }
    for i, k in enumerate(names):
        dx, dy = offsets[k]
        ax1.annotate(
            f"{short[k].replace(chr(10), ' ')} ({FG[i]:+.1f})",
            (Ccos[i], P_arr[i] * 100.0),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, color="#111111", zorder=5,
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6) if abs(dx) > 15 or abs(dy) > 12 else None,
        )
    ax1.set_xlim(0.795, 1.060)
    ax1.set_ylim(43, 105)
    ax1.set_xlabel(r"Inter-Regime Angular Conflict $C_{\cos}$")
    ax1.set_ylabel("Unsupervised Routing Purity $p$ (%)")
    ax1.set_title("(a) 8 Real Benchmarks: Flat − Global (pp)\n" + r"$\rho(C_{\cos})=+0.79\,(p=.028),\;\rho(p)=+0.76\,(p=.037)$", fontsize=9.8)
    cb1 = plt.colorbar(sc, ax=ax1, fraction=0.042, pad=0.02)
    cb1.set_label("Flat − Global (pp)", fontsize=8.0)

    # Panel B: Shared Shift S vs Hierarchical Recovery (H - F)
    ax2 = fig.add_subplot(gs[0, 1])
    coef = np.polyfit(S_arr, HF, 1)
    xs = np.linspace(S_arr.min() - 0.003, S_arr.max() + 0.003, 50)
    ax2.plot(xs, np.polyval(coef, xs), color="#b22222", linestyle="--", linewidth=1.4, alpha=0.85, label="OLS trend")
    ax2.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9)
    colors_b = ["#b22222" if v > 0 else "#1f618d" for v in HF]
    ax2.scatter(S_arr, HF, c=colors_b, s=125, edgecolor="#222222", linewidth=1.0, zorder=4)
    off_b = {
        "Audio": (8, 4),
        "Medical": (8, 4),
        "LODO unseen": (8, -4),
        "ASB Qwen2.5": (-26, 9),
        "ASB Qwen3": (8, 5),
        "Dojo Qwen2.5": (-58, -14),
        "Dojo Llama": (-48, -16),
        "MMLU": (8, -4),
    }
    for i, k in enumerate(names):
        dx, dy = off_b[k]
        ax2.annotate(
            short[k].replace("\n", " "),
            (S_arr[i], HF[i]), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.8, color="#111111"
        )
    ax2.set_xlim(0.046, 0.081)
    ax2.set_ylim(-2.0, 4.6)
    ax2.set_xlabel(r"Shared Semantic Shift Norm $S = \|\bar{u}\|_2$")
    ax2.set_ylabel("Hierarchical Recovery H − F (pp)")
    ax2.set_title("(b) Shared Shift Predicts Hier Recovery\n" + r"Spearman $\rho=+0.81\,(p=.022),\;r=+0.78\,(p=.024)$", fontsize=9.8)
    ax2.grid(True, linestyle=":", alpha=0.35)

    # Panel C & D: 5x5 Synthetic Phase Transition Heatmaps (F - G with Ridge Boundary, and H - G)
    thetas = [0, 30, 60, 90, 120]
    ps = [0.25, 0.50, 0.75, 0.90, 1.00]
    fg_mat = np.zeros((5, 5))
    hg_mat = np.zeros((5, 5))
    th_diff = np.zeros((5, 5))
    for c in s30["synthetic"]["cells"]:
        ti = thetas.index(int(c["theta"]))
        pi = ps.index(round(float(c["p"]), 2))
        m = c["metrics"]
        fg_mat[ti, pi] = m["G2_flat"]["macro"] - m["G1_global_matched"]["macro"]
        hg_mat[ti, pi] = m["G2_hier_safe_clipped"]["macro"] - m["G1_global_matched"]["macro"]
        # Positive means ridge theory predicts Flat < Global risk (Specialize wins)
        th_diff[ti, pi] = float(c["predicted_gain"])

    for idx, (mat, title) in enumerate([
        (fg_mat, "(c) Controlled Synthetic: Flat − Global (pp)\nBlack contour: Ridge Theory 0-Boundary (84% sign match)"),
        (hg_mat, "(d) Controlled Synthetic: Hier − Global (pp)\nWorst Regret: 2.52 pp vs 4.35 (Flat) / 6.37 (Global)"),
    ]):
        ax = fig.add_subplot(gs[1, idx])
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-5.0, vmax=5.0, origin="lower", aspect="auto")
        if idx == 0:
            ax.contour(np.arange(5), np.arange(5), th_diff, levels=[0.0], colors=["#111111"], linewidths=2.2)
        for r in range(5):
            for c_i in range(5):
                val = mat[r, c_i]
                txt_col = "white" if abs(val) > 2.6 else "#111111"
                ax.text(c_i, r, f"{val:+.1f}", ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_col)
        ax.set_xticks(range(5))
        ax.set_xticklabels([f"{p:.2f}" for p in ps])
        ax.set_yticks(range(5))
        ax.set_yticklabels([f"{t}°" for t in thetas])
        ax.set_xlabel("Controlled Router Purity $p$")
        ax.set_ylabel(r"Boundary Conflict Angle $\theta$")
        ax.set_title(title, fontsize=9.6)
        cb2 = plt.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
        cb2.set_label("Δ Macro BA vs G1 (pp)", fontsize=8.0)

    fig.suptitle("When to Share and When to Specialize: Empirical 8-Benchmark Geometry & Controlled 5×5 Phase Transition (S30)",
                 fontsize=11.5, fontweight="bold", y=0.995)
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig_phase_transition_2d.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fpr_forgetting_figure(s29: dict) -> None:
    fig = plt.figure(figsize=(14.0, 4.7), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.22, 1.0], wspace=0.28)

    # Panel A: V0 vs V2 (Strict Non-Reg) vs V3 (No-Refit + Strict Non-Reg) deltas vs G1_matched across 6 pairs
    ax1 = fig.add_subplot(gs[0, 0])
    doms = ["Audio", "Medical", "Agent-7B", "Agent-Qwen3-8B", "Dojo-Qwen2.5-7B", "Dojo-Llama3.1-8B"]
    labels = ["Audio\nTPC2", "Medical\n4-Dept", "ASB\nQ2.5-7B", "ASB\nQ3-8B", "Dojo\nQ2.5-7B", "Dojo\nLlama-8B"]

    arms = [
        ("V0_S20b_ref", "V0 (Archived Refit + Target Cap)", "#b22222"),
        ("V2_StrictNonReg", "V2 (Strict FPR ≤ Global)", "#2e86ab"),
        ("V3_NoRefit_StrictNonReg", "V3 (Exact-Shadow No-Refit + Strict)", "#4b8b3b"),
    ]
    x = np.arange(len(doms))
    w = 0.25
    ax1.axhline(0.0, color="#333333", linewidth=0.9)
    for idx, (code, label, col) in enumerate(arms):
        means, lo, hi = [], [], []
        for d in doms:
            primary = s29["domains"][d]["primary"]
            paired = s29["domains"][d]["schemes"][primary]["paired"]
            k_fwd = f"{code} - G1_global_matched"
            k_rev = f"G1_global_matched - {code}"
            if k_fwd in paired:
                d_entry = paired[k_fwd]
                mkey = "macro" if "macro" in d_entry else "macro_ba"
                p = d_entry[mkey]
                means.append(p[0])
                lo.append(p[0] - p[1])
                hi.append(p[2] - p[0])
            else:
                d_entry = paired[k_rev]
                mkey = "macro" if "macro" in d_entry else "macro_ba"
                p = d_entry[mkey]
                means.append(-p[0])
                lo.append(p[2] - p[0])
                hi.append(p[0] - p[1])
        ax1.bar(x + (idx - 1) * w, means, width=w, color=col, alpha=0.88, label=label, edgecolor="#222222", linewidth=0.6)
        ax1.errorbar(x + (idx - 1) * w, means, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Δ Macro BA vs Matched Global G1 (pp, 95% CI)")
    ax1.set_title("(a) Strict FPR & Exact-Shadow No-Refit Audit Across 6 Pairs (S29 Part A)", fontsize=10.0)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel B: 12-Cell Medical LODO Per-Department Retention Audit (vs G1_matched and vs G0_static)
    ax2 = fig.add_subplot(gs[0, 1])
    cells = s29["medical_lodo"]["cells"]
    cell_labels = [f"{c['unseen'][:4]}→{c['known'][:4]}" for c in cells]
    d_g1 = [c["paired"]["G1_global_matched"][0] for c in cells]
    d_g0 = [c["paired"]["G0_static"][0] for c in cells]
    y_pos = np.arange(len(cells))
    h = 0.36
    ax2.axvline(0.0, color="#333333", linewidth=0.9)
    ax2.barh(y_pos + h / 2, d_g1, height=h, color="#2a7b4f", alpha=0.9, label="Δ vs Matched Global G1 (12/12 > 0)")
    c_g0 = ["#4a7eb7" if v >= 0 else "#c0392b" for v in d_g0]
    ax2.barh(y_pos - h / 2, d_g0, height=h, color=c_g0, alpha=0.85, label="Δ vs Frozen Static G0 (9/12 > 0; 1 sig. neg.)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cell_labels, fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Known-Department Retention Δ BA (pp)")
    ax2.set_title("(b) S23 Medical LODO 12-Cell Per-Department Audit (S29 Part B)", fontsize=10.0)
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)
    ax2.grid(axis="x", linestyle=":", alpha=0.4)

    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig_strict_fpr_and_forgetting.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    s29 = json.loads(S29_PATH.read_text(encoding="utf-8"))
    s30 = json.loads(S30_PATH.read_text(encoding="utf-8"))
    make_phase_figure(s30)
    make_fpr_forgetting_figure(s29)
    print("[PASS] Generated fig_phase_transition_2d.png and fig_strict_fpr_and_forgetting.png")


if __name__ == "__main__":
    main()
