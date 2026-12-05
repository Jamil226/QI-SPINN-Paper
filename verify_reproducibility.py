#!/usr/bin/env python3
"""Standalone verification script for QI-SPINN v2 reported results and statistics.

This script runs directly against results/processed/*.csv and verifies exact
agreement with results/statistics/*.csv without requiring ../new-paper-implementation.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent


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


def compute_pairwise_comparisons(
    runs_df: pd.DataFrame,
    suite: str,
    proposed: str,
    baselines: list[str],
    windows: list[str],
) -> pd.DataFrame:
    rows = []
    for window in windows:
        sub_w = runs_df[(runs_df["window"] == window) & (runs_df["status"] == "completed")]
        for baseline in baselines:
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

            all_a = sub_w[sub_w["model"] == proposed]["rel_l2"].dropna().to_numpy()
            all_b = sub_w[sub_w["model"] == baseline]["rel_l2"].dropna().to_numpy()
            la_all = np.log10(np.maximum(all_a, 1e-12))
            lb_all = np.log10(np.maximum(all_b, 1e-12))
            t_stat, p_welch = stats.ttest_ind(la_all, lb_all, equal_var=False)
            _, p_mwu = stats.mannwhitneyu(all_a, all_b, alternative="two-sided")
            n1, n2 = len(all_a), len(all_b)
            greater = sum(1 for x in all_a for y in all_b if x > y)
            less = sum(1 for x in all_a for y in all_b if x < y)
            cliffs_d = (greater - less) / max(n1 * n2, 1)
            geom_ratio = float(np.exp(np.mean(np.log(per_bench_ratios)))) if per_bench_ratios else np.nan
            rows.append({
                "suite": suite,
                "window": window,
                "proposed": proposed,
                "baseline": baseline,
                "n_benchmarks": n_benches,
                "bench_wins_proposed": wins,
                "geom_mean_error_ratio_base_over_prop": geom_ratio,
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


def main() -> None:
    suites = [
        ("exp2_track1", 135),
        ("exp2_smib_fault", 12),
        ("exp2_track2", 120),
    ]
    total_runs = 0
    runs_by_suite = {}

    for suite, expected_n in suites:
        st = pd.read_csv(ROOT / "results" / "processed" / f"{suite}_status.csv")
        completed = int((st["status"] == "completed").sum())
        if completed != expected_n or len(st) != expected_n:
            raise AssertionError(f"{suite}: expected {expected_n} completed runs, got {completed}/{len(st)}")
        total_runs += completed
        runs_df = pd.read_csv(ROOT / "results" / "processed" / f"{suite}_runs.csv")
        runs_by_suite[suite] = runs_df

        # Verify summary medians for rel_l2 and train_time_s against saved statistics CSV
        saved_sum = pd.read_csv(ROOT / "results" / "statistics" / f"{suite}_summary.csv")
        for metric in ("rel_l2", "train_time_s"):
            sub_saved = saved_sum[saved_sum["metric"] == metric].set_index(["benchmark", "model", "window"])
            for (b, m, w), g in runs_df.groupby(["benchmark", "model", "window"]):
                vals = g[metric].dropna().to_numpy(dtype=float)
                if len(vals) == 0:
                    continue
                med = float(np.median(vals))
                ref_med = float(sub_saved.loc[(b, m, w), "median"])
                if not np.isclose(med, ref_med, rtol=1e-12, atol=1e-15):
                    raise AssertionError(f"Mismatch in {suite} {b}/{m}/{w} {metric}: {med} != {ref_med}")
        print(f"[PASS] {suite}: {completed}/{expected_n} completed runs and all summary medians match.")

    if total_runs != 267:
        raise AssertionError(f"Expected 267 total runs, got {total_runs}")

    comp_recomputed = pd.concat([
        compute_pairwise_comparisons(runs_by_suite["exp2_track1"], "exp2_track1", "M10_v2", ["M01", "M03", "C_fourier", "M10"], ["interp", "extrap"]),
        compute_pairwise_comparisons(runs_by_suite["exp2_smib_fault"], "exp2_smib_fault", "M10_v2_pw", ["M01", "M03", "M10"], ["interp", "extrap"]),
        compute_pairwise_comparisons(runs_by_suite["exp2_track2"], "exp2_track2", "M10_int_v2", ["M06_phnn", "M09_int", "C_fourier_int", "M10_int"], ["interp", "extrap", "unseen_ic"]),
    ], ignore_index=True)

    comp_saved = pd.read_csv(ROOT / "results" / "statistics" / "exp2_comparisons.csv")
    num_cols = [
        "n_benchmarks", "bench_wins_proposed", "geom_mean_error_ratio_base_over_prop",
        "median_rel_l2_proposed", "median_rel_l2_baseline", "welch_t_log10",
        "p_welch_log10", "p_mwu", "cliffs_delta", "p_welch_holm", "p_mwu_holm",
    ]
    max_diff = 0.0
    for col in num_cols:
        diff = np.max(np.abs(comp_recomputed[col].to_numpy(dtype=float) - comp_saved[col].to_numpy(dtype=float)))
        max_diff = max(max_diff, float(diff))
        if not np.allclose(comp_recomputed[col].to_numpy(dtype=float), comp_saved[col].to_numpy(dtype=float), rtol=1e-12, atol=1e-14):
            raise AssertionError(f"Statistical mismatch in column {col}: max_diff={diff}")

    print(f"[PASS] Statistical suite (26 pairwise rows): exact match with exp2_comparisons.csv (max abs diff = {max_diff:.2e}).")

    # Print key headline speedups verified from processed data
    t1_runs = runs_by_suite["exp2_track1"]
    t2_runs = runs_by_suite["exp2_track2"]
    m10_t1 = float(np.median(t1_runs[(t1_runs["model"] == "M10") & (t1_runs["window"] == "interp")]["train_time_s"]))
    m10v2_t1 = float(np.median(t1_runs[(t1_runs["model"] == "M10_v2") & (t1_runs["window"] == "interp")]["train_time_s"]))
    m10_t2 = float(np.median(t2_runs[(t2_runs["model"] == "M10_int") & (t2_runs["window"] == "interp")]["train_time_s"]))
    m10v2_t2 = float(np.median(t2_runs[(t2_runs["model"] == "M10_int_v2") & (t2_runs["window"] == "interp")]["train_time_s"]))
    print(f"[INFO] Track 1 median train time: M10={m10_t1:.1f}s vs M10_v2={m10v2_t1:.1f}s ({m10_t1/m10v2_t1:.2f}x speedup)")
    print(f"[INFO] Track 2 median train time: M10_int={m10_t2:.1f}s vs M10_int_v2={m10v2_t2:.1f}s ({m10_t2/m10v2_t2:.2f}x speedup)")


if __name__ == "__main__":
    main()
