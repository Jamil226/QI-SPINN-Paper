"""Isolated Experiment 2 runner (Track 1 & Track 2) comparing v1 baselines vs QI-SPINN v2."""
from __future__ import annotations

import copy
import json
import logging
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
IMPL = ROOT / "new-paper-implementation"
if str(IMPL) not in sys.path:
    sys.path.insert(0, str(IMPL))

from src.benchmarks.reference import reference_with_convergence  # noqa: E402
from src.benchmarks.systems import make_benchmark  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402
from src.losses.pinn_losses import pinn_terms, time_derivative  # noqa: E402
from src.models.integrated import HNNVectorField, StructuredVectorField  # noqa: E402
from src.models.integrators import integrate_trajectory  # noqa: E402
from src.models.pinn import DirectPINN, count_params  # noqa: E402
from src.training.io import canonical_hash, light_environment, load_yaml, safe_dir, write_json, write_yaml  # noqa: E402
from src.training.runner import resolve_device, run_id_for  # noqa: E402

from models import DirectPINN_v2, PiecewiseDirectPINN_v2, StructuredVectorField_v2  # noqa: E402

LOG_KEYS = ["total", "physics", "initial_condition", "energy", "stability"]


def _logger(run_dir: Path) -> logging.Logger:
    lg = logging.getLogger(f"exp2:{run_dir}")
    lg.handlers.clear()
    lg.setLevel(logging.INFO)
    fh = logging.FileHandler(run_dir / "execution.log")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    lg.addHandler(fh)
    lg.propagate = False
    return lg


def _sync(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def build_track1_model(cfg: dict, dim: int, dtype: torch.dtype):
    m = cfg["model"]
    b = cfg["benchmark"]
    arch = m.get("arch", "direct_v1")
    if arch == "direct_v2":
        return DirectPINN_v2(dim, b["train_window"], feature_kw=m.get("feature_kw", {}),
                             width=m["width"], depth=m["depth"], dtype=dtype,
                             positive_output=m.get("positive_output", False))
    if arch == "piecewise_v2":
        return PiecewiseDirectPINN_v2(dim, m["switch_times"], b["train_window"],
                                      feature_kw=m.get("feature_kw", {}),
                                      width=m["width"], depth=m["depth"], dtype=dtype)
    return DirectPINN(dim, b["train_window"], m["features"], m.get("feature_kw", {}),
                      m["width"], m["depth"], m.get("activation", "tanh"), dtype,
                      positive_output=m.get("positive_output", False))


def _track1_loss(model, bench, tc, ts, tinit, x0, lw, e_off, switch_times=None):
    loss, terms = pinn_terms(model, bench, tc, ts, tinit, x0, lw, e_off)
    if switch_times and hasattr(model, "segments"):
        cont = torch.zeros((), dtype=tc.dtype, device=tc.device)
        for i, tsw in enumerate(switch_times):
            tsw_t = torch.tensor([[float(tsw)]], dtype=tc.dtype, device=tc.device)
            cont = cont + ((model.segments[i](tsw_t) - model.segments[i + 1](tsw_t)) ** 2).mean()
        loss = loss + 25.0 * cont
    return loss, terms


def run_exp2_track1(cfg: dict, out_root: str | Path) -> dict:
    out_root = safe_dir(out_root)
    rid = run_id_for(cfg)
    run_dir = out_root / rid
    status_p = run_dir / "status.json"
    if run_dir.exists():
        old = load_yaml(run_dir / "config.yaml")
        if canonical_hash(old) == canonical_hash(cfg) and (status_p.exists() and json.loads(status_p.read_text()).get("status") == "completed"):
            return {"run_id": rid, "status": "skipped_completed", "run_dir": str(run_dir)}

    run_dir.mkdir(parents=True, exist_ok=True)
    write_yaml(run_dir / "config.yaml", cfg)
    write_json(run_dir / "environment.json", light_environment())
    lg = _logger(run_dir)
    write_json(status_p, {"status": "running", "started_unix": time.time()})
    wall0 = time.perf_counter()

    try:
        dtype = torch.float64 if cfg["run"].get("precision", "float64") == "float64" else torch.float32
        torch.set_default_dtype(dtype)
        dev = resolve_device(cfg)
        bench = make_benchmark(cfg["benchmark"]["name"], **cfg["benchmark"].get("kwargs", {}))
        torch.manual_seed(cfg["run"]["seed"])
        model = build_track1_model(cfg, bench.dim, dtype).to(dev)
        switch_times = cfg["model"].get("switch_times")

        tr, lw = cfg["training"], cfg["loss"]
        t0w, t1w = cfg["benchmark"]["train_window"]
        x0 = torch.tensor(cfg["benchmark"]["x0"], dtype=dtype, device=dev).reshape(1, -1)
        tinit = torch.tensor([[float(t0w)]], dtype=dtype, device=dev)
        e_off = float(bench.energy(0.0, bench.equilibrium()[None, :], np)[0])
        gen = torch.Generator().manual_seed(10_000 + int(cfg["run"]["seed"]))
        opt = torch.optim.Adam(model.parameters(), lr=tr["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tr["adam_iters"], eta_min=tr["lr"] * 0.05)

        history = []
        every = tr.get("log_every", 50)
        sw_pts = cfg["benchmark"].get("switch_points")

        def _sample_t1(n_pts: int, deterministic: bool = False):
            if sw_pts:
                bounds = [float(t0w)] + [float(s) for s in sw_pts] + [float(t1w)]
                parts = []
                per = max(16, n_pts // (len(bounds) - 1))
                for lo, hi in zip(bounds[:-1], bounds[1:]):
                    eps = 1e-4 * (hi - lo)
                    if deterministic:
                        parts.append(torch.linspace(lo + eps, hi - eps, per, dtype=dtype))
                    else:
                        parts.append(lo + eps + (hi - lo - 2 * eps) * torch.rand(per, dtype=dtype, generator=gen))
                return torch.cat(parts).reshape(-1, 1).to(dev)
            if deterministic:
                return torch.linspace(t0w, t1w, n_pts, dtype=dtype).reshape(-1, 1).to(dev)
            return (t0w + (t1w - t0w) * torch.rand(n_pts, 1, generator=gen, dtype=dtype)).to(dev)

        t_start = time.perf_counter()
        for it in range(tr["adam_iters"]):
            tc = _sample_t1(tr["n_col"], deterministic=False)
            ts = _sample_t1(tr.get("n_stab", tr["n_col"]), deterministic=False)
            opt.zero_grad(set_to_none=True)
            loss, terms = _track1_loss(model, bench, tc, ts, tinit, x0, lw, e_off, switch_times)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at Adam iteration {it}")
            loss.backward()
            opt.step()
            sched.step()
            if it % every == 0 or it == tr["adam_iters"] - 1:
                history.append({"iter": it, "phase": "adam", "total": loss.item(),
                                **{k: float(terms[k].detach()) for k in LOG_KEYS[1:]}})

        lbfgs_reverted = False
        if tr.get("lbfgs_iters", 0) > 0:
            n = tr["n_col"]
            tc = _sample_t1(n, deterministic=True)
            h = (t1w - t0w) / max(1, (n - 1))
            ts = tc[:-1] + h / 2
            pre = copy.deepcopy(model.state_dict())
            pre_loss, _ = _track1_loss(model, bench, tc, ts, tinit, x0, lw, e_off, switch_times)
            lb = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=tr["lbfgs_iters"], history_size=50,
                                   tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")
            k = [0]

            def closure():
                lb.zero_grad(set_to_none=True)
                l_val, t_val = _track1_loss(model, bench, tc, ts, tinit, x0, lw, e_off, switch_times)
                l_val.backward()
                if k[0] % every == 0:
                    history.append({"iter": tr["adam_iters"] + k[0], "phase": "lbfgs", "total": l_val.item(),
                                    **{kk: float(t_val[kk].detach()) for kk in LOG_KEYS[1:]}})
                k[0] += 1
                return l_val

            try:
                lb.step(closure)
            except Exception as exc:
                lg.warning(f"L-BFGS exception: {exc}")
            final, _ = _track1_loss(model, bench, tc, ts, tinit, x0, lw, e_off, switch_times)
            if not torch.isfinite(final) or final > pre_loss:
                model.load_state_dict(pre)
                lbfgs_reverted = True

        _sync(dev)
        train_time_s = time.perf_counter() - t_start
        torch.save({"model": model.state_dict(), "history": history}, run_dir / "checkpoint.pt")
        pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)

        # Evaluate
        ev, b = cfg["evaluation"], cfg["benchmark"]
        dt = ev.get("dt", 0.002)
        windows = b["eval_windows"]
        t_all = np.round(np.arange(0.0, max(w[1] for w in windows.values()) + dt / 2, dt), 12)
        ref, rinfo = reference_with_convergence(bench, b["x0"], t_all, cfg["reference"]["method"],
                                                cfg["reference"]["rtol"], cfg["reference"]["atol"])
        tt = torch.tensor(t_all, dtype=dtype, device=dev).reshape(-1, 1)
        _, xp, xd = time_derivative(model, tt)
        xp, xd = xp.detach().cpu().numpy(), xd.detach().cpu().numpy()

        E_p, E_r = bench.energy(t_all, xp, np), bench.energy(t_all, ref, np)
        dE_p = (bench.grad_energy(t_all, xp, np) * xd).sum(1) + bench.energy_explicit_dt(t_all, xp, np)
        P_p, P_r = bench.power(t_all, xp, np), bench.power(t_all, ref, np)
        E_eq = float(bench.energy(0.0, bench.equilibrium()[None, :], np)[0])
        scale = max(abs(float(E_r[0]) - E_eq), 1e-12)
        tol = float(ev.get("viol_tol_rel", 1e-6)) * scale
        cond = ev.get("stability_condition", "none")

        out_w = {}
        for wname, (a, c) in windows.items():
            msk = (t_all >= a - 1e-12) & (t_all <= c + 1e-12)
            tw = t_all[msk]
            d = M.accuracy_metrics(xp[msk], ref[msk], bench.state_names)
            d["energy_drift_from_E0"] = M.energy_drift(E_p[msk], E_r[0], scale)
            d["energy_error_vs_ref_max"] = float(np.max(np.abs(E_p[msk] - E_r[msk])) / scale)
            d.update({k + "_self": v / scale for k, v in M.energy_balance(dE_p[msk], P_p[msk], tw).items()})
            d.update({k + "_vs_ref": v / scale for k, v in M.energy_balance(dE_p[msk], P_r[msk], tw).items()})
            d.update(M.oscillation_metrics(tw, xp[msk, 0], ref[msk, 0]))
            if cond == "energy_nonincreasing":
                d.update(M.stability_metrics(dE_p[msk], tol))
            out_w[wname] = d

        cols = bench.state_names
        pd.DataFrame({"t": t_all, **{f"{c}_pred": xp[:, i] for i, c in enumerate(cols)},
                      **{f"d{c}dt_pred": xd[:, i] for i, c in enumerate(cols)}}).to_csv(run_dir / "predictions.csv", index=False)
        pd.DataFrame({"t": t_all, **{f"{c}_ref": ref[:, i] for i, c in enumerate(cols)}}).to_csv(run_dir / "reference_solution.csv", index=False)

        dev_p = next(model.parameters()).device
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = rss if platform.system() == "Darwin" else rss * 1024
        runtime = {
            "train_time_s": train_time_s, "wall_time_s": time.perf_counter() - wall0,
            "peak_rss_bytes_process": int(rss), "device": str(dev_p),
            "device_name": torch.cuda.get_device_name(dev_p) if dev_p.type == "cuda" else platform.processor(),
            "lbfgs_reverted": lbfgs_reverted,
        }
        metrics = {
            "run_id": rid, "model_id": cfg["model"]["id"], "benchmark": cfg["benchmark"]["tag"],
            "seed": cfg["run"]["seed"], "n_params": count_params(model),
            "final_train_loss": float(history[-1]["total"]), "reference": rinfo, "windows": out_w,
        }
        write_json(run_dir / "metrics.json", metrics)
        write_json(run_dir / "runtime.json", runtime)
        write_json(status_p, {"status": "completed", "finished_unix": time.time()})
        lg.info("completed")
        return {"run_id": rid, "status": "completed", "run_dir": str(run_dir)}
    except Exception as exc:
        import traceback
        lg.error(traceback.format_exc())
        write_json(status_p, {"status": "failed", "reason": repr(exc)})
        return {"run_id": rid, "status": "failed", "reason": repr(exc), "run_dir": str(run_dir)}


def build_track2_model(cfg: dict, dim: int, bench=None, dtype: torch.dtype = torch.float64):
    m = cfg["model"]
    arch = m["arch"]
    if arch == "hnn":
        J0, _, _ = bench.structure(torch.zeros(1), torch.zeros(1, dim))
        return HNNVectorField(dim, J0, width=m["width"], depth=m["depth"], dtype=dtype)
    if arch == "structured_v2":
        return StructuredVectorField_v2(
            dim, feature_kw=m.get("feature_kw", {}), width=m["width"], depth=m["depth"],
            learn_energy=m.get("learn_energy", False), dissipative=m.get("dissipative", True),
            split_dissipation=m.get("split_dissipation", False), driven=m.get("driven", False), dtype=dtype,
        )
    if arch == "structured":
        return StructuredVectorField(
            dim, feature_kind=m.get("features", "identity"), feature_kw=m.get("feature_kw", {}),
            width=m["width"], depth=m["depth"], learn_energy=m.get("learn_energy", False),
            dissipative=m.get("dissipative", True), split_dissipation=m.get("split_dissipation", False),
            driven=m.get("driven", False), dtype=dtype,
        )
    raise ValueError(f"unknown Track 2 arch {arch}")


def _sample_domain(bench, n: int, gen: torch.Generator, domain_lo, domain_hi, t0w: float, t1w: float,
                   dtype: torch.dtype, dev: torch.device):
    lo = torch.tensor(domain_lo, dtype=dtype)
    hi = torch.tensor(domain_hi, dtype=dtype)
    u = torch.rand(n, bench.dim, generator=gen, dtype=dtype)
    x = (lo + (hi - lo) * u).to(dev)
    t = (t0w + (t1w - t0w) * torch.rand(n, generator=gen, dtype=dtype)).to(dev)
    return t, x


def _integrate_eval(model, bench, x0_np, t_all: np.ndarray, method: str, n_substeps: int,
                    dtype: torch.dtype, dev: torch.device, use_known_energy: bool):
    model.eval()
    t_tensor = torch.tensor(t_all, dtype=dtype, device=dev)
    x0 = torch.tensor(x0_np, dtype=dtype, device=dev).reshape(1, -1)

    def vf(t, x):
        if use_known_energy:
            gE = bench.grad_energy(t.expand(x.shape[0]), x, torch)
            return model(t, x, grad_E=gE)
        return model(t, x)

    with torch.no_grad():
        xs = integrate_trajectory(vf, x0, t_tensor, method=method, n_substeps=n_substeps)
        xd = vf(t_tensor, xs[0])
    return xs[0].detach().cpu().numpy(), xd.detach().cpu().numpy()


def run_exp2_track2(cfg: dict, out_root: str | Path) -> dict:
    out_root = safe_dir(out_root)
    rid = run_id_for(cfg)
    run_dir = out_root / rid
    status_p = run_dir / "status.json"
    if run_dir.exists():
        old = load_yaml(run_dir / "config.yaml")
        if canonical_hash(old) == canonical_hash(cfg) and (status_p.exists() and json.loads(status_p.read_text()).get("status") == "completed"):
            return {"run_id": rid, "status": "skipped_completed", "run_dir": str(run_dir)}

    run_dir.mkdir(parents=True, exist_ok=True)
    write_yaml(run_dir / "config.yaml", cfg)
    write_json(run_dir / "environment.json", light_environment())
    lg = _logger(run_dir)
    write_json(status_p, {"status": "running", "started_unix": time.time()})
    wall0 = time.perf_counter()

    try:
        dtype = torch.float64 if cfg["run"].get("precision", "float64") == "float64" else torch.float32
        torch.set_default_dtype(dtype)
        dev = resolve_device(cfg)
        torch.manual_seed(cfg["run"]["seed"])
        tr, lw, b = cfg["training"], cfg["loss"], cfg["benchmark"]
        bench = make_benchmark(b["name"], **b.get("kwargs", {}))
        model = build_track2_model(cfg, bench.dim, bench=bench, dtype=dtype).to(dev)
        use_known_energy = (cfg["model"]["arch"] in ("structured", "structured_v2") and not cfg["model"].get("learn_energy", False))

        gen = torch.Generator().manual_seed(10_000 + int(cfg["run"]["seed"]))
        opt = torch.optim.Adam(model.parameters(), lr=tr["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tr["adam_iters"], eta_min=tr["lr"] * 0.05)
        t0w, t1w = b["train_window"]
        dom_lo, dom_hi = b["state_domain"]
        history = []
        every = tr.get("log_every", 50)
        t_start = time.perf_counter()

        def _t2_loss(tc, xc):
            f_true = bench.f(tc, xc, torch)
            if use_known_energy:
                gE = bench.grad_energy(tc, xc, torch)
                g_pred = model(tc, xc, grad_E=gE)
            else:
                g_pred = model(tc, xc)
                gE = bench.grad_energy(tc, xc, torch)
            lp = ((g_pred - f_true) ** 2).sum(-1).mean()
            if lw.get("energy", 0.0) > 0:
                le = (((gE * g_pred).sum(-1) - bench.power(tc, xc, torch)) ** 2).mean()
            else:
                le = torch.zeros((), dtype=dtype, device=dev)
            return lw.get("physics", 1.0) * lp + lw.get("energy", 0.0) * le, lp, le

        for it in range(tr["adam_iters"]):
            tc, xc = _sample_domain(bench, tr["n_col"], gen, dom_lo, dom_hi, t0w, t1w, dtype, dev)
            opt.zero_grad(set_to_none=True)
            loss, lp, le = _t2_loss(tc, xc)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at iteration {it}")
            loss.backward()
            opt.step()
            sched.step()
            if it % every == 0 or it == tr["adam_iters"] - 1:
                history.append({"iter": it, "phase": "adam", "total": float(loss.detach()),
                                "physics": float(lp.detach()), "energy": float(le.detach())})

        lbfgs_reverted = False
        if tr.get("lbfgs_iters", 0) > 0:
            tc_fix, xc_fix = _sample_domain(bench, tr["n_col"], gen, dom_lo, dom_hi, t0w, t1w, dtype, dev)
            pre = copy.deepcopy(model.state_dict())
            pre_loss, _, _ = _t2_loss(tc_fix, xc_fix)
            lb = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=tr["lbfgs_iters"], history_size=40,
                                   tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")
            k = [0]

            def closure():
                lb.zero_grad(set_to_none=True)
                l_val, lp_v, le_v = _t2_loss(tc_fix, xc_fix)
                l_val.backward()
                if k[0] % every == 0:
                    history.append({"iter": tr["adam_iters"] + k[0], "phase": "lbfgs",
                                    "total": float(l_val.detach()), "physics": float(lp_v.detach()), "energy": float(le_v.detach())})
                k[0] += 1
                return l_val

            try:
                lb.step(closure)
            except Exception as exc:
                lg.warning(f"L-BFGS exception: {exc}")
            fin_loss, _, _ = _t2_loss(tc_fix, xc_fix)
            if not torch.isfinite(fin_loss) or fin_loss > pre_loss:
                model.load_state_dict(pre)
                lbfgs_reverted = True

        _sync(dev)
        train_time_s = time.perf_counter() - t_start
        torch.save({"model": model.state_dict(), "history": history}, run_dir / "checkpoint.pt")
        pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)

        ev = cfg["evaluation"]
        dt = ev.get("dt", 0.01)
        integrator = ev.get("integrator", "midpoint" if bench.regime in ("conservative", "invariant") else "rk4")
        substeps = int(ev.get("n_substeps", 2))
        windows = b["eval_windows"]
        t_all = np.round(np.arange(0.0, max(w[1] for w in windows.values()) + dt / 2, dt), 12)
        ref, rinfo = reference_with_convergence(bench, b["x0"], t_all, cfg["reference"]["method"],
                                                cfg["reference"]["rtol"], cfg["reference"]["atol"])
        xp, xd = _integrate_eval(model, bench, b["x0"], t_all, integrator, substeps, dtype, dev, use_known_energy)

        E_p, E_r = bench.energy(t_all, xp, np), bench.energy(t_all, ref, np)
        dE_p = (bench.grad_energy(t_all, xp, np) * xd).sum(1) + bench.energy_explicit_dt(t_all, xp, np)
        P_p, P_r = bench.power(t_all, xp, np), bench.power(t_all, ref, np)
        E_eq = float(bench.energy(0.0, bench.equilibrium()[None, :], np)[0])
        scale = max(abs(float(E_r[0]) - E_eq), 1e-12)
        tol = float(ev.get("viol_tol_rel", 1e-6)) * scale
        cond = ev.get("stability_condition", "none")

        out_w = {}
        for wname, (a, c) in windows.items():
            msk = (t_all >= a - 1e-12) & (t_all <= c + 1e-12)
            tw = t_all[msk]
            d = M.accuracy_metrics(xp[msk], ref[msk], bench.state_names)
            d["energy_drift_from_E0"] = M.energy_drift(E_p[msk], E_r[0], scale)
            d["energy_error_vs_ref_max"] = float(np.max(np.abs(E_p[msk] - E_r[msk])) / scale)
            d.update({k + "_self": v / scale for k, v in M.energy_balance(dE_p[msk], P_p[msk], tw).items()})
            d.update({k + "_vs_ref": v / scale for k, v in M.energy_balance(dE_p[msk], P_r[msk], tw).items()})
            d["integrated_balance_defect"] = M.integrated_balance_defect(E_p[msk], P_p[msk], tw) / scale
            d.update(M.oscillation_metrics(tw, xp[msk, 0], ref[msk, 0]))
            if cond != "none":
                d.update(M.stability_metrics(dE_p[msk], tol))
            out_w[wname] = d

        if "unseen_x0" in b:
            ux0 = b["unseen_x0"]
            t_u = t_all[t_all <= b["train_window"][1]]
            ref_u, _ = reference_with_convergence(bench, ux0, t_u, cfg["reference"]["method"],
                                                  cfg["reference"]["rtol"], cfg["reference"]["atol"])
            xp_u, _ = _integrate_eval(model, bench, ux0, t_u, integrator, substeps, dtype, dev, use_known_energy)
            du = M.accuracy_metrics(xp_u, ref_u, bench.state_names)
            Eu_p, Eu_r = bench.energy(t_u, xp_u, np), bench.energy(t_u, ref_u, np)
            u_scale = max(abs(float(Eu_r[0]) - E_eq), 1e-12)
            du["energy_drift_from_E0"] = M.energy_drift(Eu_p, Eu_r[0], u_scale)
            du["energy_error_vs_ref_max"] = float(np.max(np.abs(Eu_p - Eu_r)) / u_scale)
            out_w["unseen_ic"] = du

        cols = bench.state_names
        pd.DataFrame({"t": t_all, **{f"{c}_pred": xp[:, i] for i, c in enumerate(cols)},
                      **{f"d{c}dt_pred": xd[:, i] for i, c in enumerate(cols)}}).to_csv(run_dir / "predictions.csv", index=False)
        pd.DataFrame({"t": t_all, **{f"{c}_ref": ref[:, i] for i, c in enumerate(cols)}}).to_csv(run_dir / "reference_solution.csv", index=False)

        dev_p = next(model.parameters()).device
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = rss if platform.system() == "Darwin" else rss * 1024
        runtime = {
            "train_time_s": train_time_s, "wall_time_s": time.perf_counter() - wall0,
            "peak_rss_bytes_process": int(rss), "device": str(dev_p),
            "device_name": torch.cuda.get_device_name(dev_p) if dev_p.type == "cuda" else platform.processor(),
            "lbfgs_reverted": lbfgs_reverted,
        }
        metrics = {
            "run_id": rid, "model_id": cfg["model"]["id"], "benchmark": cfg["benchmark"]["tag"],
            "seed": cfg["run"]["seed"], "n_params": count_params(model),
            "final_train_loss": float(history[-1]["total"]), "reference": rinfo, "windows": out_w,
        }
        write_json(run_dir / "metrics.json", metrics)
        write_json(run_dir / "runtime.json", runtime)
        write_json(status_p, {"status": "completed", "finished_unix": time.time()})
        lg.info("completed")
        return {"run_id": rid, "status": "completed", "run_dir": str(run_dir)}
    except Exception as exc:
        import traceback
        lg.error(traceback.format_exc())
        write_json(status_p, {"status": "failed", "reason": repr(exc)})
        return {"run_id": rid, "status": "failed", "reason": repr(exc), "run_dir": str(run_dir)}

