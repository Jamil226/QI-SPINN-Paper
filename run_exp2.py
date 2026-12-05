#!/usr/bin/env python3
"""Run Experiment 2 suites on CUDA, aggregate results, compute stats, and generate tables/figures."""
from __future__ import annotations

import argparse
import copy
import csv
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

EXP2 = Path(__file__).resolve().parent
ROOT = EXP2.parent
IMPL = ROOT / "new-paper-implementation"
sys.path.insert(0, str(EXP2))
sys.path.insert(0, str(IMPL))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

from src.benchmarks.systems import make_benchmark  # noqa: E402
from src.models.pinn import DirectPINN, count_params, width_for_budget  # noqa: E402
from src.training.io import load_yaml, safe_dir, write_yaml  # noqa: E402
from src.training.runner import run_id_for  # noqa: E402
from src.training.track2_runner import build_track2_model, count_track2_params, width_for_track2_budget  # noqa: E402

from models import width_for_v2_track1, width_for_v2_track2  # noqa: E402
from runner import run_exp2_track1, run_exp2_track2  # noqa: E402


def deep_update(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def expand(suite_path: Path):
    S = load_yaml(suite_path)
    is_t2 = int(S.get("track", 1)) == 2
    cfgs = []
    for btag, bspec in S["benchmarks"].items():
        for mid, mspec in S["models"].items():
            for seed in S["seeds"]:
                cfg = deep_update(S["base"], {"benchmark": {**bspec, "tag": btag}})
                cfg = deep_update(cfg, bspec.get("model_override", {}))
                cfg = deep_update(cfg, mspec.get("override", {}))
                cfg["model"] = deep_update(cfg.get("model", {}), {k: v for k, v in mspec.items() if k != "override"})
                cfg["model"]["id"] = mid
                cfg["run"] = {**cfg.get("run", {}), "suite": S["suite"], "seed": seed}
                cfgs.append(cfg)

    ref = S.get("match_params_to")
    if ref:
        by_b = {}
        for c in cfgs:
            by_b.setdefault(c["benchmark"]["tag"], []).append(c)
        for btag, group in by_b.items():
            base_c = next((c for c in group if c["model"]["id"] == ref), None)
            if base_c is None:
                continue
            dim = make_benchmark(base_c["benchmark"]["name"], **base_c["benchmark"].get("kwargs", {})).dim
            if is_t2:
                target = count_track2_params(build_track2_model(base_c, dim))
                for c in group:
                    if c["model"]["id"] == ref:
                        continue
                    arch = c["model"]["arch"]
                    if arch == "structured_v2":
                        w, _ = width_for_v2_track2(
                            target, dim, feature_kw=c["model"].get("feature_kw", {}),
                            depth=c["model"]["depth"], learn_energy=c["model"].get("learn_energy", False),
                            dissipative=c["model"].get("dissipative", True),
                            split_dissipation=c["model"].get("split_dissipation", False),
                            driven=c["model"].get("driven", False),
                        )
                    else:
                        w, _ = width_for_track2_budget(target, c, dim)
                    c["model"]["width"] = w
            else:
                target = count_params(DirectPINN(dim, [0, 1], base_c["model"]["features"],
                                                 base_c["model"].get("feature_kw", {}),
                                                 base_c["model"]["width"], base_c["model"]["depth"]))
                for c in group:
                    if c["model"]["id"] == ref:
                        continue
                    arch = c["model"].get("arch", "direct_v1")
                    if arch in ("direct_v2", "piecewise_v2"):
                        w, _ = width_for_v2_track1(
                            target, dim, c["benchmark"]["train_window"],
                            feature_kw=c["model"].get("feature_kw", {}),
                            depth=c["model"]["depth"],
                            switch_times=c["model"].get("switch_times"),
                        )
                    else:
                        w, _ = width_for_budget(target, dim, [0, 1], c["model"]["features"],
                                                c["model"].get("feature_kw", {}), c["model"]["depth"])
                    c["model"]["width"] = w
    return S, cfgs


def _worker(args):
    cfg, out_root, is_t2, threads = args
    torch.set_num_threads(threads)
    t = time.time()
    res = run_exp2_track2(cfg, out_root) if is_t2 else run_exp2_track1(cfg, out_root)
    res["elapsed_s"] = time.time() - t
    return res


def aggregate_suite(suite: str):
    import json
    S = load_yaml(EXP2 / "configs" / f"{suite}.yaml")
    raw = ROOT / S["out_root"]
    rows, status = [], []
    KEY = ["rel_l2", "rmse", "max_abs", "energy_drift_from_E0", "energy_error_vs_ref_max",
           "energy_rate_mae_vs_ref", "integrated_balance_defect", "phase_error_rad_final", "viol_rate"]
    for d in sorted(raw.iterdir()):
        if not d.is_dir():
            continue
        cfg = load_yaml(d / "config.yaml")
        st = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
        base = {"run_id": d.name, "benchmark": cfg["benchmark"]["tag"], "model": cfg["model"]["id"],
                "seed": cfg["run"]["seed"], "status": st.get("status"), "reason": st.get("reason", "")}
        status.append(base)
        if st.get("status") != "completed":
            continue
        m = json.loads((d / "metrics.json").read_text())
        rt = json.loads((d / "runtime.json").read_text())
        for w, vals in m["windows"].items():
            rows.append({**base, "window": w, "n_params": m["n_params"], "train_time_s": rt["train_time_s"],
                         "final_train_loss": m["final_train_loss"], **{k: vals.get(k, np.nan) for k in KEY}})
    df, st_df = pd.DataFrame(rows), pd.DataFrame(status)
    for sub in ("results/processed", "results/statistics"):
        (EXP2 / sub).mkdir(parents=True, exist_ok=True)
    df.to_csv(EXP2 / f"results/processed/{suite}_runs.csv", index=False)
    st_df.to_csv(EXP2 / f"results/processed/{suite}_status.csv", index=False)

    summ = []
    for (b, m, w), g in df.groupby(["benchmark", "model", "window"]):
        for k in KEY + ["train_time_s", "n_params"]:
            x = g[k].astype(float).to_numpy()
            x = x[np.isfinite(x)]
            if x.size == 0:
                continue
            sd = float(np.std(x, ddof=1)) if x.size > 1 else np.nan
            summ.append({"benchmark": b, "model": m, "window": w, "metric": k, "n": x.size,
                         "mean": float(x.mean()), "sd": sd, "median": float(np.median(x))})
    pd.DataFrame(summ).to_csv(EXP2 / f"results/statistics/{suite}_summary.csv", index=False)
    return df, st_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only-bench", default=None)
    ap.add_argument("--only-seed", type=int, default=None)
    a = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU not available!"
    print(f"GPU verified: {torch.cuda.get_device_name(0)}")

    S, cfgs = expand(EXP2 / "configs" / f"{a.suite}.yaml")
    if a.only_bench:
        keep = set(a.only_bench.split(","))
        cfgs = [c for c in cfgs if c["benchmark"]["tag"] in keep]
    if a.only_seed is not None:
        cfgs = [c for c in cfgs if c["run"]["seed"] == a.only_seed]

    out_root = ROOT / S["out_root"]
    is_t2 = int(S.get("track", 1)) == 2
    print(f"{len(cfgs)} runs -> {out_root}")
    for c in cfgs[:min(10, len(cfgs))]:
        print(" ", run_id_for(c), "width", c["model"]["width"])
    if a.dry_run:
        return

    cdir = EXP2 / "configs" / a.suite
    cdir.mkdir(parents=True, exist_ok=True)
    for c in cfgs:
        write_yaml(cdir / f"{run_id_for(c)}.yaml", c)

    ctx = mp.get_context("spawn")
    tasks = [(c, out_root, is_t2, a.threads) for c in cfgs]
    with ctx.Pool(a.workers) as pool:
        for res in pool.imap_unordered(_worker, tasks):
            print(res["status"], res["run_id"], f"{res['elapsed_s']:.1f}s", res.get("reason", ""), flush=True)

    df, st = aggregate_suite(a.suite)
    print(st["status"].value_counts().to_dict())


if __name__ == "__main__":
    main()

