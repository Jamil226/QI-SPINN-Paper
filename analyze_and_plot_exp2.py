#!/usr/bin/env python3
"""Statistical analysis, numbered table export, and 600-DPI figure generation for Experiment 2."""
from __future__ import annotations

import glob
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

EXP2_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP2_DIR.parent
SRC_ROOT = ROOT_DIR / "new-paper-implementation"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from src.visualization.style import MODEL_COLORS, MODEL_LABELS, apply_style, save_figure

COLORS = {
    **MODEL_COLORS,
    "M10_v2": "#0072B2",      # deep blue
    "M10_v2_pw": "#0072B2",   # deep blue
    "M10_int_v2": "#0072B2",  # deep blue
}
LABELS = {
    **MODEL_LABELS,
    "M01": "M01 (Baseline MLP)",
    "M03": "M03 (Fourier-MLP)",
    "C_fourier": "C_fourier (Fixed Fourier)",
    "M10": "M10 (QI-SPINN v1)",
    "M10_v2": "M10_v2 (QI-SPINN v2)",
    "M10_v2_pw": "M10_v2_pw (Piecewise QI-SPINN v2)",
    "M06_phnn": "M06_phnn (Port-Ham. NN)",
    "M09_int": "M09_int (MLP-VecField)",
    "C_fourier_int": "C_fourier_int (Fourier-VecField)",
    "M10_int": "M10_int (QI-VecField v1)",
    "M10_int_v2": "M10_int_v2 (QI-VecField v2)",
}
SHORT_LABELS = {
    "M01": "M01",
    "M03": "M03",
    "C_fourier": "C_fourier",
    "M10": "M10 (v1)",
    "M10_v2": "M10_v2 (ours)",
    "M10_v2_pw": "M10_v2_pw (ours)",
    "M06_phnn": "M06_phnn",
    "M09_int": "M09_int",
    "C_fourier_int": "C_fourier_int",
    "M10_int": "M10_int (v1)",
    "M10_int_v2": "M10_int_v2 (ours)",
}

BENCH_LABELS = {
    "ho_conservative": "HO Cons.",
    "ho_damped": "HO Damped",
    "ho_heavily_damped": "HO Heavy",
    "duffing_damped": "Duffing Damped",
    "duffing_driven": "Duffing Driven",
    "van_der_pol": "Van der Pol",
    "lotka_volterra": "Lotka-Volterra",
    "nonlinear_pendulum": "Pendulum",
    "double_pendulum": "Double Pend.",
    "smib_legacy": "SMIB Legacy",
    "smib_kundur_fault": "SMIB 3-Phase Fault",
}


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return adj


def compute_pairwise_comparisons(runs_df: pd.DataFrame, suite: str, proposed: str, baselines: list[str], windows: list[str]) -> pd.DataFrame:
    rows = []
    for window in windows:
        sub_w = runs_df[(runs_df["window"] == window) & (runs_df["status"] == "completed")]
        for baseline in baselines:
            per_bench_p = []
            per_bench_ratios = []
            wins = 0
            n_benches = 0
            for bench in sorted(sub_w["benchmark"].unique()):
                a = sub_w[(sub_w["benchmark"] == bench) & (sub_w["model"] == proposed)]["rel_l2"].dropna().to_numpy()
                b = sub_w[(sub_w["benchmark"] == bench) & (sub_w["model"] == baseline)]["rel_l2"].dropna().to_numpy()
                if len(a) == 0 or len(b) == 0:
                    continue
                n_benches += 1
                med_a = float(np.median(a))
                med_b = float(np.median(b))
                if med_a < med_b:
                    wins += 1
                per_bench_ratios.append(med_b / max(med_a, 1e-12))
                la = np.log10(np.maximum(a, 1e-12))
                lb = np.log10(np.maximum(b, 1e-12))
                if len(la) >= 2 and len(lb) >= 2:
                    _, p_t = stats.ttest_ind(la, lb, equal_var=False)
                else:
                    p_t = 1.0
                per_bench_p.append(float(p_t) if np.isfinite(p_t) else 1.0)

            # Pooled comparison across all runs in window on log10(rel_l2)
            all_a = sub_w[sub_w["model"] == proposed]["rel_l2"].dropna().to_numpy()
            all_b = sub_w[sub_w["model"] == baseline]["rel_l2"].dropna().to_numpy()
            la_all = np.log10(np.maximum(all_a, 1e-12))
            lb_all = np.log10(np.maximum(all_b, 1e-12))
            t_stat, p_welch = stats.ttest_ind(la_all, lb_all, equal_var=False)
            u_stat, p_mwu = stats.mannwhitneyu(all_a, all_b, alternative="two-sided")
            # Cliff's delta (negative means proposed < baseline, i.e., lower error)
            n1, n2 = len(all_a), len(all_b)
            greater = sum(1 for x in all_a for y in all_b if x > y)
            less = sum(1 for x in all_a for y in all_b if x < y)
            cliffs_d = (greater - less) / max(n1 * n2, 1)
            geom_speedup = float(np.exp(np.mean(np.log(per_bench_ratios)))) if per_bench_ratios else np.nan
            rows.append({
                "suite": suite,
                "window": window,
                "proposed": proposed,
                "baseline": baseline,
                "n_benchmarks": n_benches,
                "bench_wins_proposed": wins,
                "geom_mean_error_ratio_base_over_prop": geom_speedup,
                "median_rel_l2_proposed": float(np.median(all_a)),
                "median_rel_l2_baseline": float(np.median(all_b)),
                "welch_t_log10": float(t_stat),
                "p_welch_log10": float(p_welch),
                "p_mwu": float(p_mwu),
                "cliffs_delta": float(cliffs_d),
            })

    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_welch_holm"] = holm_bonferroni(out["p_welch_log10"].tolist())
        out["p_mwu_holm"] = holm_bonferroni(out["p_mwu"].tolist())
    return out


def _df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def export_table(df: pd.DataFrame, stem: str, caption: str, label: str) -> None:
    for fmt in ("csv", "markdown", "latex"):
        (EXP2_DIR / "tables" / fmt).mkdir(parents=True, exist_ok=True)
    df.to_csv(EXP2_DIR / "tables" / "csv" / f"{stem}.csv", index=False)

    md_lines = [f"**{caption}**\n", _df_to_md(df)]
    (EXP2_DIR / "tables" / "markdown" / f"{stem}.md").write_text("\n".join(md_lines) + "\n")

    tex_body = df.to_latex(index=False, escape=True)
    tex = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\small\n"
        f"{tex_body}"
        "\\end{table}\n"
    )
    (EXP2_DIR / "tables" / "latex" / f"{stem}.tex").write_text(tex)


def format_pivot_summary(summary_df: pd.DataFrame, benchmarks: list[str], models: list[str], windows: list[str]) -> pd.DataFrame:
    rows = []
    for b in benchmarks:
        for w in windows:
            row = {"Benchmark": BENCH_LABELS.get(b, b), "Window": w}
            for m in models:
                sub = summary_df[(summary_df["benchmark"] == b) & (summary_df["model"] == m) & (summary_df["window"] == w) & (summary_df["metric"] == "rel_l2")]
                if sub.empty:
                    row[SHORT_LABELS.get(m, m)] = "—"
                else:
                    med = float(sub["median"].iloc[0])
                    row[SHORT_LABELS.get(m, m)] = f"{med:.4g}"
            rows.append(row)
        # Add training time row (from interp)
        t_row = {"Benchmark": BENCH_LABELS.get(b, b), "Window": "train_time_s"}
        for m in models:
            sub = summary_df[(summary_df["benchmark"] == b) & (summary_df["model"] == m) & (summary_df["window"] == "interp") & (summary_df["metric"] == "train_time_s")]
            t_row[SHORT_LABELS.get(m, m)] = f"{float(sub['median'].iloc[0]):.1f}s" if not sub.empty else "—"
        rows.append(t_row)
    return pd.DataFrame(rows)


def plot_fig01_track1(runs_t1: pd.DataFrame, sum_t1: pd.DataFrame) -> None:
    apply_style()
    benches = [
        "ho_conservative", "ho_damped", "ho_heavily_damped",
        "duffing_damped", "van_der_pol", "lotka_volterra",
        "nonlinear_pendulum", "double_pendulum", "smib_legacy",
    ]
    models = ["M01", "M03", "C_fourier", "M10", "M10_v2"]
    x = np.arange(len(benches))
    width = 0.16

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 9.8), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.0, 0.8]})

    for ax, window, title in [
        (axes[0], "interp", "(A) Track 1 Interpolation Relative $L^2$ Error (lower is better)"),
        (axes[1], "extrap", "(B) Track 1 Extrapolation Relative $L^2$ Error (lower is better)"),
    ]:
        for idx, m in enumerate(models):
            meds, q25s, q75s = [], [], []
            for b in benches:
                vals = runs_t1[(runs_t1["benchmark"] == b) & (runs_t1["model"] == m) & (runs_t1["window"] == window)]["rel_l2"].to_numpy()
                meds.append(np.median(vals))
                q25s.append(np.percentile(vals, 25))
                q75s.append(np.percentile(vals, 75))
            meds = np.array(meds)
            yerr = np.vstack([np.maximum(meds - np.array(q25s), 0), np.maximum(np.array(q75s) - meds, 0)])
            offset = (idx - 2) * width
            ax.bar(x + offset, meds, width=width, color=COLORS[m], edgecolor="black", linewidth=0.4, label=LABELS[m], yerr=yerr, capsize=2, error_kw={"elinewidth": 0.8})
        ax.set_yscale("log")
        ax.set_ylabel("Relative $L^2$ Error")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(True, which="both", axis="y", alpha=0.28, linestyle="--")

    # Panel C: median training time
    ax_t = axes[2]
    for idx, m in enumerate(models):
        times = []
        for b in benches:
            vals = runs_t1[(runs_t1["benchmark"] == b) & (runs_t1["model"] == m) & (runs_t1["window"] == "interp")]["train_time_s"].to_numpy()
            times.append(np.median(vals))
        offset = (idx - 2) * width
        ax_t.bar(x + offset, times, width=width, color=COLORS[m], edgecolor="black", linewidth=0.4)
    ax_t.set_ylabel("Train Time (s)")
    ax_t.set_title("(C) Median Wall-Clock Training Time on NVIDIA RTX 5000 Ada", loc="left", fontweight="bold")
    ax_t.grid(True, axis="y", alpha=0.28, linestyle="--")
    ax_t.set_xticks(x)
    ax_t.set_xticklabels([BENCH_LABELS[b] for b in benches], rotation=22, ha="right")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fancybox=False, edgecolor="#CCCCCC")
    fig.suptitle("Figure 1: Experiment 2 Track 1 Direct PINN Comparison Across 9 Benchmarks", y=1.06, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_figure(fig, EXP2_DIR / "figures" / "exp2_fig01_track1_comparison")
    plt.close(fig)


def load_run_csv(suite: str, bench: str, model: str, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    pattern = str(EXP2_DIR / "results" / "raw" / suite / f"{suite}__{bench}__{model}__s{seed}__*")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(pattern)
    run_dir = Path(matches[0])
    pred = pd.read_csv(run_dir / "predictions.csv")
    ref = pd.read_csv(run_dir / "reference_solution.csv")
    return pred, ref


def plot_fig02_smib_fault(runs_smib: pd.DataFrame) -> None:
    apply_style()
    models = ["M01", "M03", "M10", "M10_v2_pw"]
    fig = plt.figure(figsize=(11.5, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], hspace=0.35, wspace=0.26)
    ax_delta = fig.add_subplot(gs[0, 0])
    ax_omega = fig.add_subplot(gs[1, 0], sharex=ax_delta)
    ax_bar = fig.add_subplot(gs[:, 1])

    _, ref = load_run_csv("exp2_smib_fault", "smib_kundur_fault", "M10_v2_pw", seed=0)
    t_ref = ref["t"].to_numpy()
    ax_delta.plot(t_ref, ref["delta_ref"].to_numpy(), color="black", lw=2.0, ls="-", label="DOP853 Reference", zorder=5)
    ax_omega.plot(t_ref, ref["omega_ref"].to_numpy(), color="black", lw=2.0, ls="-", zorder=5)

    styles = {"M01": ":", "M03": "--", "M10": "-.", "M10_v2_pw": "-"}
    lws = {"M01": 1.3, "M03": 1.4, "M10": 1.4, "M10_v2_pw": 2.0}
    for m in models:
        pred, _ = load_run_csv("exp2_smib_fault", "smib_kundur_fault", m, seed=0)
        t = pred["t"].to_numpy()
        ax_delta.plot(t, pred["delta_pred"].to_numpy(), color=COLORS[m], ls=styles[m], lw=lws[m], label=LABELS[m], alpha=0.92)
        ax_omega.plot(t, pred["omega_pred"].to_numpy(), color=COLORS[m], ls=styles[m], lw=lws[m], alpha=0.92)

    for ax in (ax_delta, ax_omega):
        ax.axvline(0.20, color="#666666", ls="--", lw=0.9, alpha=0.8)
        ax.axvline(0.35, color="#666666", ls="--", lw=0.9, alpha=0.8)
        ax.axvline(1.00, color="#B22222", ls=":", lw=1.1, alpha=0.85)
        ax.axvspan(0.20, 0.35, color="#F4A582", alpha=0.18)
        ax.grid(True, alpha=0.25, ls="--")

    ax_delta.text(0.275, -0.42, "Fault", ha="center", va="bottom", fontsize=7.5, color="#8B0000",
                  bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.0))
    ax_delta.text(1.04, -0.42, "Extrap. ->", ha="left", va="bottom", fontsize=7.5, color="#B22222",
                  bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.0))
    ax_delta.set_ylabel(r"Rotor Angle $\delta$ (rad)")
    ax_delta.set_title("(A) Rotor Angle Trajectory (Seed 0)", loc="left", fontweight="bold")
    ax_omega.set_ylabel(r"Speed Dev. $\Delta\omega$ (pu)")
    ax_omega.set_xlabel("Time $t$ (s)")
    ax_omega.set_title("(B) Rotor Speed Deviation (Seed 0)", loc="left", fontweight="bold")

    # Right panel: Interp & Extrap bar chart across 3 seeds
    x = np.arange(len(models))
    w = 0.34
    for wi, (win, hatch, col_alpha) in enumerate([("interp", "", 0.95), ("extrap", "//", 0.65)]):
        meds = [np.median(runs_smib[(runs_smib["model"] == m) & (runs_smib["window"] == win)]["rel_l2"]) for m in models]
        bars = ax_bar.bar(x + (wi - 0.5) * w, meds, width=w, color=[COLORS[m] for m in models], alpha=col_alpha, hatch=hatch, edgecolor="black", linewidth=0.6, label=f"{win} window")
        for bar, val in zip(bars, meds):
            ax_bar.text(bar.get_x() + bar.get_width() / 2, val * 1.08, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=0)
    ax_bar.set_yscale("log")
    ax_bar.set_ylim(0.03, 3.0)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([SHORT_LABELS[m] for m in models], rotation=15, ha="right")
    ax_bar.set_ylabel("Median Relative $L^2$ Error (log)")
    ax_bar.set_title("(C) Interp (solid) vs. Extrap (hatched)", loc="left", fontweight="bold")
    ax_bar.grid(True, which="both", axis="y", alpha=0.25, ls="--")

    handles, labels = ax_delta.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fancybox=False, edgecolor="#CCCCCC")
    fig.suptitle("Figure 2: SMIB 3-Phase Fault Switching Benchmark (Piecewise QI-SPINN v2 vs. Baselines)", y=1.08, fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_figure(fig, EXP2_DIR / "figures" / "exp2_fig02_smib_fault_switching")
    plt.close(fig)


def plot_fig03_track2_summary(runs_t2: pd.DataFrame) -> None:
    apply_style()
    benches = [
        "ho_conservative", "ho_damped", "duffing_damped", "duffing_driven",
        "van_der_pol", "lotka_volterra", "nonlinear_pendulum", "double_pendulum",
    ]
    models = ["M06_phnn", "M09_int", "C_fourier_int", "M10_int", "M10_int_v2"]
    x = np.arange(len(benches))
    width = 0.16

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.6), sharex=True)
    for ax, window, title in [
        (axes[0], "extrap", "(A) Track 2 Extrapolation Relative $L^2$ Error (Unseen Future Time)"),
        (axes[1], "unseen_ic", "(B) Track 2 Unseen Initial Condition Relative $L^2$ Error (Zero-Shot Generalization)"),
    ]:
        for idx, m in enumerate(models):
            meds, q25s, q75s = [], [], []
            for b in benches:
                vals = runs_t2[(runs_t2["benchmark"] == b) & (runs_t2["model"] == m) & (runs_t2["window"] == window)]["rel_l2"].to_numpy()
                meds.append(np.median(vals))
                q25s.append(np.percentile(vals, 25))
                q75s.append(np.percentile(vals, 75))
            meds = np.array(meds)
            yerr = np.vstack([np.maximum(meds - np.array(q25s), 0), np.maximum(np.array(q75s) - meds, 0)])
            offset = (idx - 2) * width
            ax.bar(x + offset, meds, width=width, color=COLORS[m], edgecolor="black", linewidth=0.4, label=LABELS[m], yerr=yerr, capsize=2, error_kw={"elinewidth": 0.8})
        ax.set_yscale("log")
        ax.set_ylabel("Relative $L^2$ Error")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(True, which="both", axis="y", alpha=0.28, linestyle="--")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([BENCH_LABELS[b] for b in benches], rotation=20, ha="right")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fancybox=False, edgecolor="#CCCCCC")
    fig.suptitle("Figure 3: Experiment 2 Track 2 Pure Physics-Informed Vector-Field Rollout Across 8 Benchmarks", y=1.06, fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_figure(fig, EXP2_DIR / "figures" / "exp2_fig03_track2_extrap_unseen")
    plt.close(fig)


def plot_fig04_track2_trajectories(runs_t2: pd.DataFrame) -> None:
    apply_style()
    models = ["M09_int", "C_fourier_int", "M10_int", "M10_int_v2"]
    styles = {"M09_int": "--", "C_fourier_int": ":", "M10_int": "-.", "M10_int_v2": "-"}
    lws = {"M09_int": 1.3, "C_fourier_int": 1.3, "M10_int": 1.4, "M10_int_v2": 2.0}

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2))
    for ax, bench, title, t_cut in [
        (axes[0], "duffing_damped", "(A) Damped Duffing $x(t)$", 10.0),
        (axes[1], "duffing_driven", "(B) Driven Duffing $x(t)$", 10.0),
    ]:
        _, ref = load_run_csv("exp2_track2", bench, "M10_int_v2", seed=0)
        # reference_solution.csv has x_ref
        t_r = ref["t"].to_numpy()
        ax.plot(t_r, ref["x_ref"].to_numpy(), color="black", lw=2.0, label="DOP853 Reference", zorder=5)
        for m in models:
            pred, _ = load_run_csv("exp2_track2", bench, m, seed=0)
            ax.plot(pred["t"].to_numpy(), pred["x_pred"].to_numpy(), color=COLORS[m], ls=styles[m], lw=lws[m], label=LABELS[m], alpha=0.92)
        ax.axvline(t_cut, color="#B22222", ls=":", lw=1.0)
        ax.set_xlabel("Time $t$")
        ax.set_ylabel("Position $x(t)$")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(True, alpha=0.25, ls="--")

    # Panel C: Training time speedup across all 8 Track 2 benchmarks
    ax_s = axes[2]
    t_models = ["M06_phnn", "M09_int", "C_fourier_int", "M10_int", "M10_int_v2"]
    med_times = [np.median(runs_t2[(runs_t2["model"] == m) & (runs_t2["window"] == "interp")]["train_time_s"]) for m in t_models]
    bars = ax_s.bar(np.arange(len(t_models)), med_times, color=[COLORS[m] for m in t_models], edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, med_times):
        ax_s.text(bar.get_x() + bar.get_width() / 2, val + 2.5, f"{val:.1f}s", ha="center", va="bottom", fontsize=7.5)
    ax_s.set_xticks(np.arange(len(t_models)))
    ax_s.set_xticklabels([SHORT_LABELS[m] for m in t_models], rotation=22, ha="right")
    ax_s.set_ylabel("Median Train Time (s)")
    ax_s.set_ylim(0, max(med_times) * 1.18)
    ax_s.set_title("(C) Track 2 Wall-Clock Time (2.5x Speedup)", loc="left", fontweight="bold")
    ax_s.grid(True, axis="y", alpha=0.25, ls="--")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=True, fancybox=False, edgecolor="#CCCCCC")
    fig.suptitle("Figure 4: Driven/Damped Trajectory Fidelity and Cayley Unitary Speedup (Track 2)", y=1.12, fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    save_figure(fig, EXP2_DIR / "figures" / "exp2_fig04_track2_trajectories")
    plt.close(fig)


def main() -> None:
    runs_t1 = pd.read_csv(EXP2_DIR / "results" / "processed" / "exp2_track1_runs.csv")
    sum_t1 = pd.read_csv(EXP2_DIR / "results" / "statistics" / "exp2_track1_summary.csv")
    runs_smib = pd.read_csv(EXP2_DIR / "results" / "processed" / "exp2_smib_fault_runs.csv")
    sum_smib = pd.read_csv(EXP2_DIR / "results" / "statistics" / "exp2_smib_fault_summary.csv")
    runs_t2 = pd.read_csv(EXP2_DIR / "results" / "processed" / "exp2_track2_runs.csv")
    sum_t2 = pd.read_csv(EXP2_DIR / "results" / "statistics" / "exp2_track2_summary.csv")

    # 1. Statistical comparisons
    comp_t1 = compute_pairwise_comparisons(runs_t1, "exp2_track1", "M10_v2", ["M01", "M03", "C_fourier", "M10"], ["interp", "extrap"])
    comp_smib = compute_pairwise_comparisons(runs_smib, "exp2_smib_fault", "M10_v2_pw", ["M01", "M03", "M10"], ["interp", "extrap"])
    comp_t2 = compute_pairwise_comparisons(runs_t2, "exp2_track2", "M10_int_v2", ["M06_phnn", "M09_int", "C_fourier_int", "M10_int"], ["interp", "extrap", "unseen_ic"])
    comp_all = pd.concat([comp_t1, comp_smib, comp_t2], ignore_index=True)
    comp_all.to_csv(EXP2_DIR / "results" / "statistics" / "exp2_comparisons.csv", index=False)

    # 2. Export numbered tables starting at Table 3
    t1_benches = ["ho_conservative", "ho_damped", "ho_heavily_damped", "duffing_damped", "van_der_pol", "lotka_volterra", "nonlinear_pendulum", "double_pendulum", "smib_legacy"]
    tab3 = format_pivot_summary(sum_t1, t1_benches, ["M01", "M03", "C_fourier", "M10", "M10_v2"], ["interp", "extrap"])
    export_table(tab3, "exp2_tab03_track1_summary", "Table 3: Experiment 2 Track 1 median relative L2 error and training time across 9 dynamical systems (3 seeds).", "tab:exp2_track1")

    tab4 = format_pivot_summary(sum_smib, ["smib_kundur_fault"], ["M01", "M03", "M10", "M10_v2_pw"], ["interp", "extrap"])
    export_table(tab4, "exp2_tab04_smib_fault", "Table 4: Experiment 2 SMIB 3-phase fault switching benchmark (Piecewise QI-SPINN v2 vs. baselines).", "tab:exp2_smib_fault")

    t2_benches = ["ho_conservative", "ho_damped", "duffing_damped", "duffing_driven", "van_der_pol", "lotka_volterra", "nonlinear_pendulum", "double_pendulum"]
    tab5 = format_pivot_summary(sum_t2, t2_benches, ["M06_phnn", "M09_int", "C_fourier_int", "M10_int", "M10_int_v2"], ["interp", "extrap", "unseen_ic"])
    export_table(tab5, "exp2_tab05_track2_summary", "Table 5: Experiment 2 Track 2 pure physics-informed vector-field median relative L2 error and training time across 8 benchmarks (3 seeds).", "tab:exp2_track2")

    tab6 = comp_all[[
        "suite", "window", "proposed", "baseline", "bench_wins_proposed", "n_benchmarks",
        "geom_mean_error_ratio_base_over_prop", "p_welch_holm", "p_mwu_holm", "cliffs_delta"
    ]].copy()
    tab6.columns = ["Suite", "Window", "Proposed", "Baseline", "Wins", "Total", "GeomRatio(Base/Prop)", "p_Welch_Holm", "p_MWU_Holm", "CliffsDelta"]
    for col in ["GeomRatio(Base/Prop)"]:
        tab6[col] = tab6[col].map(lambda v: f"{v:.2f}x" if pd.notna(v) else "—")
    for col in ["p_Welch_Holm", "p_MWU_Holm"]:
        tab6[col] = tab6[col].map(lambda v: f"{v:.3e}")
    tab6["CliffsDelta"] = tab6["CliffsDelta"].map(lambda v: f"{v:+.3f}")
    export_table(tab6, "exp2_tab06_statistical_comparisons", "Table 6: Holm-Bonferroni corrected Welch t-test (on log10 rel_l2), Mann-Whitney U, and Cliff's delta comparing QI-SPINN v2 against baselines.", "tab:exp2_stats")

    # 3. Generate 600-DPI PNG and TIFF figures (no PDFs)
    plot_fig01_track1(runs_t1, sum_t1)
    plot_fig02_smib_fault(runs_smib)
    plot_fig03_track2_summary(runs_t2)
    plot_fig04_track2_trajectories(runs_t2)
    print("Done generating tables and 600-DPI figures in experiment2/.")


if __name__ == "__main__":
    main()

