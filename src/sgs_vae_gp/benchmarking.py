from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import norm

from . import sgs_core as core


def classify_sbt_ic(ic: float) -> str:
    """Basic Ic classes after Robertson-style CPT soil behavior grouping."""
    try:
        ic = float(ic)
    except Exception:
        return "unclassified"
    if not np.isfinite(ic):
        return "unclassified"
    if ic < 1.31:
        return "SBT1 gravelly sand/sand"
    if ic < 2.05:
        return "SBT2 clean sand to silty sand"
    if ic < 2.60:
        return "SBT3 sand mixtures"
    if ic < 2.95:
        return "SBT4 silt mixtures"
    if ic < 3.60:
        return "SBT5 clay mixtures/clay"
    return "SBT6 organic/fine-grained"


def _parse_holdout_ids(value: str | Iterable[str]) -> list[str]:
    if isinstance(value, str):
        return [x.strip() for x in value.split(",") if x.strip()]
    return [str(x).strip() for x in value if str(x).strip()]


def _infer_layer_id(z: float, rec: dict, interfaces: list[str], num_layers: int) -> float:
    z_top = rec.get("z_top", np.nan)
    z_bot = rec.get("z_bot", np.nan)
    if not (np.isfinite(z_top) and np.isfinite(z_bot)):
        return np.nan
    z_if = []
    for name in interfaces:
        val = rec.get("interfaces", {}).get(name, np.nan)
        z_if.append(float(val) if np.isfinite(val) else np.nan)
    for layer_id in range(1, num_layers + 1):
        top = z_top if layer_id == 1 else z_if[layer_id - 2]
        bot = z_if[layer_id - 1] if layer_id < num_layers else z_bot
        if np.isfinite(top) and np.isfinite(bot) and bot <= z <= top:
            return float(layer_id)
    return np.nan


def build_profile_table(meta: dict, interfaces: list[str], num_layers: int,
                        cpt_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for cid, df in cpt_map.items():
        rec = meta.get(cid, {})
        x = float(rec.get("x", np.nan))
        y = float(rec.get("y", np.nan))
        for _, row in df.iterrows():
            z = float(row.get("z", np.nan))
            layer_id = row.get("ID", np.nan)
            if not np.isfinite(layer_id):
                layer_id = _infer_layer_id(z, rec, interfaces, num_layers)
            ic = float(row.get("Ic", np.nan)) if "Ic" in row else np.nan
            out = {
                "cpt_id": cid,
                "x": x,
                "y": y,
                "z": z,
                "layer_id": int(layer_id) if np.isfinite(layer_id) else np.nan,
                "Ic": ic,
                "sbt_class": classify_sbt_ic(ic),
                "ln_qc": float(row.get("ln_qc", np.nan)),
            }
            for col in ("qc", "fs", "u", "Rf"):
                if col in row:
                    out[col] = float(row.get(col, np.nan))
            rows.append(out)
    table = pd.DataFrame(rows)
    if "fs" in table.columns:
        table["ln_fs"] = np.log(pd.to_numeric(table["fs"], errors="coerce").clip(lower=1e-9))
    if "Rf" in table.columns:
        table["ln_Rf"] = np.log(pd.to_numeric(table["Rf"], errors="coerce").clip(lower=1e-9))
    return table


def metric_dict(obs, pred, std=None) -> dict:
    obs = np.asarray(obs, float)
    pred = np.asarray(pred, float)
    mask = np.isfinite(obs) & np.isfinite(pred)
    if std is not None:
        std = np.asarray(std, float)
        mask = mask & np.isfinite(std)
    obs = obs[mask]
    pred = pred[mask]
    if obs.size == 0:
        return {"N": 0, "MAE": np.nan, "RMSE": np.nan, "Bias": np.nan,
                "Coverage_pm1sigma": np.nan, "Coverage_pm2sigma": np.nan}
    err = pred - obs
    out = {
        "N": int(obs.size),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "Bias": float(np.mean(err)),
    }
    if std is not None:
        s = np.clip(std[mask], 1e-9, None)
        out["Coverage_pm1sigma"] = float(np.mean(np.abs(err) <= s))
        out["Coverage_pm2sigma"] = float(np.mean(np.abs(err) <= 2.0 * s))
    else:
        out["Coverage_pm1sigma"] = np.nan
        out["Coverage_pm2sigma"] = np.nan
    return out


def median_metric_dict(obs, pred_median, std=None) -> dict:
    base = metric_dict(obs, pred_median, std)
    out = {}
    for key, value in base.items():
        if key == "N":
            continue
        if key.startswith("Coverage_"):
            out[key.replace("Coverage_", "Coverage_median_")] = value
        else:
            out[f"{key}_median"] = value
    return out


def _range_from_bins(dist: np.ndarray, gamma: np.ndarray, fallback: float,
                     min_value: float, target: float = 0.85) -> float:
    mask = np.isfinite(dist) & np.isfinite(gamma) & (dist > 0)
    dist = dist[mask]
    gamma = gamma[mask]
    if dist.size < 20:
        return float(max(min_value, fallback))
    order = np.argsort(dist)
    dist = dist[order]
    gamma = gamma[order]
    bins = np.array_split(np.arange(dist.size), min(14, max(4, dist.size // 200)))
    centers = []
    semivars = []
    for idx in bins:
        if idx.size == 0:
            continue
        centers.append(float(np.median(dist[idx])))
        semivars.append(float(np.median(gamma[idx])))
    if not centers:
        return float(max(min_value, fallback))
    centers = np.asarray(centers)
    semivars = np.asarray(semivars)
    sill_target = target * float(np.nanpercentile(gamma, 90))
    hit = np.where(semivars >= sill_target)[0]
    if hit.size:
        return float(max(min_value, centers[int(hit[0])]))
    return float(max(min_value, fallback))


def _estimate_variogram(df: pd.DataFrame, values_ns: np.ndarray, seed: int,
                        max_pairs: int = 80000) -> dict:
    coords = df[["x", "y", "z"]].to_numpy(float)
    vals = np.asarray(values_ns, float)
    n = vals.size
    rng = np.random.default_rng(seed)
    if n < 4:
        return {"range_xy": 50.0, "range_z": 1.0, "nugget": 0.05, "sill": 1.0}
    m = min(max_pairs, max(1000, n * 20))
    a = rng.integers(0, n, size=m)
    b = rng.integers(0, n, size=m)
    keep = a != b
    a = a[keep]
    b = b[keep]
    dxy = np.hypot(coords[a, 0] - coords[b, 0], coords[a, 1] - coords[b, 1])
    dz = np.abs(coords[a, 2] - coords[b, 2])
    gamma = 0.5 * (vals[a] - vals[b]) ** 2
    small = gamma[(dxy < 10.0) & (dz < 0.20)]
    nugget = float(np.nanpercentile(small, 25)) if small.size >= 20 else 0.05
    nugget = float(np.clip(nugget, 0.01, 0.35))
    hmask = (dz <= 0.15) & (dxy > 0.0)
    vmask = (dxy <= 1e-6) & (dz > 0.0)
    fallback_xy = float(np.nanmedian(dxy[dxy > 0]) / 2.0) if np.any(dxy > 0) else 50.0
    fallback_z = float(np.nanmedian(dz[dz > 0]) / 2.0) if np.any(dz > 0) else 1.0
    range_xy = _range_from_bins(dxy[hmask], gamma[hmask], fallback_xy, min_value=10.0)
    range_z = _range_from_bins(dz[vmask], gamma[vmask], fallback_z, min_value=0.20)
    return {"range_xy": range_xy, "range_z": range_z, "nugget": nugget, "sill": 1.0}


def _scaled_coords(df: pd.DataFrame, model: dict) -> np.ndarray:
    rxy = max(float(model["range_xy"]), 1e-6)
    rz = max(float(model["range_z"]), 1e-6)
    arr = df[["x", "y", "z"]].to_numpy(float)
    return np.column_stack([arr[:, 0] / rxy, arr[:, 1] / rxy, arr[:, 2] / rz])


def _predict_basic_sgs_layer(train_df: pd.DataFrame, target_df: pd.DataFrame,
                             variable: str, seed: int, n_realizations: int,
                             num_neighbors: int, rebuild_every: int) -> tuple[pd.DataFrame, dict]:
    train_vals = pd.to_numeric(train_df[variable], errors="coerce").to_numpy(float)
    valid_train = np.isfinite(train_vals)
    train_df = train_df.loc[valid_train].reset_index(drop=True)
    train_vals = train_vals[valid_train]
    target_vals = pd.to_numeric(target_df[variable], errors="coerce").to_numpy(float)
    valid_target = np.isfinite(target_vals)
    target_df = target_df.loc[valid_target].reset_index(drop=True)
    target_vals = target_vals[valid_target]
    if train_vals.size < 4 or target_vals.size == 0:
        return pd.DataFrame(), {}

    ns = core.NormalScore(train_vals)
    train_ns = ns.forward(train_vals)
    model = _estimate_variogram(train_df, train_ns, seed=seed)
    train_scaled_base = _scaled_coords(train_df, model)
    target_scaled = _scaled_coords(target_df, model)
    nugget = float(model["nugget"])
    spatial_sill = max(1e-6, 1.0 - nugget)
    rng = np.random.default_rng(seed)
    sims_ns = np.zeros((target_df.shape[0], n_realizations), dtype=float)

    for real in range(n_realizations):
        cond_coords = train_scaled_base.copy()
        cond_vals = train_ns.astype(float).copy()
        tree = cKDTree(cond_coords)
        added_since_rebuild = 0
        order = rng.permutation(target_df.shape[0])
        for idx in order:
            if added_since_rebuild >= rebuild_every:
                tree = cKDTree(cond_coords)
                added_since_rebuild = 0
            q = target_scaled[idx]
            k = min(int(num_neighbors), cond_vals.size)
            dists, neigh = tree.query(q, k=k)
            neigh = np.atleast_1d(neigh).astype(int)
            pts = cond_coords[neigh]
            vals = cond_vals[neigh]
            dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
            K = spatial_sill * np.exp(-3.0 * dmat)
            np.fill_diagonal(K, 1.0 + 1e-8)
            dvec = np.linalg.norm(pts - q[None, :], axis=1)
            kvec = spatial_sill * np.exp(-3.0 * dvec)
            try:
                weights = np.linalg.solve(K, kvec)
            except np.linalg.LinAlgError:
                weights = np.linalg.lstsq(K, kvec, rcond=None)[0]
            mu = float(np.dot(weights, vals))
            var = float(max(1.0 - np.dot(weights, kvec), 1e-6))
            sim_val = float(rng.normal(mu, math.sqrt(var)))
            sims_ns[idx, real] = sim_val
            cond_coords = np.vstack([cond_coords, q])
            cond_vals = np.append(cond_vals, sim_val)
            added_since_rebuild += 1

    sims = ns.inverse(sims_ns)
    pred_mean = np.mean(sims, axis=1)
    pred_median = np.median(sims, axis=1)
    pred_std = np.std(sims, axis=1, ddof=1) if n_realizations > 1 else np.zeros(target_df.shape[0])
    out = target_df.copy()
    out[f"{variable}_obs"] = target_vals
    out[f"{variable}_pred"] = pred_mean
    out[f"{variable}_pred_median"] = pred_median
    out["pred_std"] = pred_std
    out["abs_err"] = np.abs(pred_mean - target_vals)
    out["abs_err_median"] = np.abs(pred_median - target_vals)
    return out, model


def run_basic_sgs_benchmark(meta: dict, interfaces: list[str], num_layers: int,
                            cpt_map: dict[str, pd.DataFrame], rounds_csv: str | Path,
                            output_dir: str | Path, variable: str = "ln_qc",
                            n_realizations: int = 32, num_neighbors: int = 24,
                            rebuild_every: int = 32, seed: int = 42) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table = build_profile_table(meta, interfaces, num_layers, cpt_map)
    rounds = pd.read_csv(rounds_csv)
    pair_frames = []
    round_rows = []
    vario_rows = []
    for _, rr in rounds.iterrows():
        round_id = int(rr["round"])
        holdout_ids = _parse_holdout_ids(rr["holdout_ids"])
        start = time.perf_counter()
        train = table[~table["cpt_id"].isin(holdout_ids)].copy()
        target = table[table["cpt_id"].isin(holdout_ids)].copy()
        layer_frames = []
        for layer_id, target_layer in target.groupby("layer_id", dropna=True):
            train_layer = train[train["layer_id"] == layer_id].copy()
            pred_layer, model = _predict_basic_sgs_layer(
                train_layer, target_layer, variable=variable,
                seed=seed + round_id * 100 + int(layer_id),
                n_realizations=n_realizations, num_neighbors=num_neighbors,
                rebuild_every=rebuild_every,
            )
            if pred_layer.empty:
                continue
            pred_layer["round"] = round_id
            pred_layer["method"] = "Basic SGS"
            layer_frames.append(pred_layer)
            vario_rows.append({
                "round": round_id,
                "layer_id": int(layer_id),
                "range_xy": model.get("range_xy", np.nan),
                "range_z": model.get("range_z", np.nan),
                "nugget": model.get("nugget", np.nan),
                "sill": model.get("sill", np.nan),
            })
        elapsed = time.perf_counter() - start
        if layer_frames:
            pred = pd.concat(layer_frames, ignore_index=True)
            pred["elapsed_s"] = elapsed
            pair_frames.append(pred)
            metrics = metric_dict(pred[f"{variable}_obs"], pred[f"{variable}_pred"], pred["pred_std"])
            metrics.update(median_metric_dict(pred[f"{variable}_obs"], pred[f"{variable}_pred_median"], pred["pred_std"]))
        else:
            metrics = metric_dict([], [])
        row = {"round": round_id, "holdout_ids": ", ".join(holdout_ids),
               "elapsed_s": elapsed, "n_realizations": n_realizations,
               "num_neighbors": num_neighbors}
        row.update(metrics)
        round_rows.append(row)
        print(f"[BASIC SGS] Round {round_id:02d}: MAE={row['MAE']:.3f}, RMSE={row['RMSE']:.3f}, elapsed={elapsed:.1f}s")

    pairs = pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame()
    rounds_out = pd.DataFrame(round_rows)
    vario_out = pd.DataFrame(vario_rows)
    if not pairs.empty and variable == "ln_qc":
        pairs = pairs.rename(columns={"ln_qc_obs": "ln_qc_obs", "ln_qc_pred": "ln_qc_pred"})
    pairs.to_csv(output_dir / f"basic_sgs_pairs_{variable}.csv", index=False)
    rounds_out.to_csv(output_dir / f"basic_sgs_rounds_{variable}.csv", index=False)
    vario_out.to_csv(output_dir / f"basic_sgs_variograms_{variable}.csv", index=False)
    return {
        "pairs": str(output_dir / f"basic_sgs_pairs_{variable}.csv"),
        "rounds": str(output_dir / f"basic_sgs_rounds_{variable}.csv"),
        "variograms": str(output_dir / f"basic_sgs_variograms_{variable}.csv"),
    }


def _ci_summary(df: pd.DataFrame, method: str) -> list[dict]:
    rows = []
    for col in (
        "MAE", "RMSE", "Bias", "Coverage_pm1sigma", "Coverage_pm2sigma",
        "MAE_median", "RMSE_median", "Bias_median",
        "Coverage_median_pm1sigma", "Coverage_median_pm2sigma",
        "elapsed_s",
    ):
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(float)
        if vals.size == 0:
            continue
        std = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        half = 1.96 * std / math.sqrt(vals.size) if vals.size > 1 else 0.0
        rows.append({
            "method": method, "metric": col, "n_rounds": int(vals.size),
            "mean": float(np.mean(vals)), "std": std, "ci95_halfwidth": half,
        })
    return rows


def _add_mean_and_median_metrics(row: dict, frame: pd.DataFrame,
                                 obs_col: str = "ln_qc_obs",
                                 pred_col: str = "ln_qc_pred",
                                 median_col: str = "ln_qc_pred_median",
                                 std_col: str = "pred_std") -> dict:
    row.update(metric_dict(frame[obs_col], frame[pred_col], frame[std_col] if std_col in frame else None))
    if median_col in frame.columns:
        row.update(median_metric_dict(frame[obs_col], frame[median_col], frame[std_col] if std_col in frame else None))
    return row


def write_review_artifacts(validation_dir: str | Path, benchmark_dir: str | Path,
                           output_dir: str | Path) -> None:
    validation_dir = Path(validation_dir)
    benchmark_dir = Path(benchmark_dir)
    output_dir = Path(output_dir)
    fig_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    combined_pairs = []
    vae_pairs_path = validation_dir / "pairs_all.csv"
    vae_method = "GeoVAE-GP"
    if vae_pairs_path.exists():
        vae = pd.read_csv(vae_pairs_path)
        if "method" in vae.columns and vae["method"].notna().any():
            vae_method = str(vae["method"].dropna().iloc[0])
        elif "correction_mode" in vae.columns and (vae["correction_mode"].fillna("none") != "none").any():
            vae_method = "GeoVAE-GP-KC"
        vae["method"] = vae_method
        combined_pairs.append(vae)
    sgs_pairs_path = benchmark_dir / "basic_sgs_pairs_ln_qc.csv"
    if sgs_pairs_path.exists():
        sgs = pd.read_csv(sgs_pairs_path)
        if "ln_qc_obs" not in sgs.columns and "ln_qc_obs" in sgs:
            pass
        sgs["method"] = "Basic SGS"
        combined_pairs.append(sgs)
    if not combined_pairs:
        return
    pairs = pd.concat(combined_pairs, ignore_index=True, sort=False)
    pairs.to_csv(output_dir / "combined_prediction_pairs.csv", index=False)

    summary_rows = []
    for method, grp in pairs.groupby("method"):
        row = {"method": method}
        _add_mean_and_median_metrics(row, grp)
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(output_dir / "method_metrics.csv", index=False)
    _write_common_support_metrics(pairs, output_dir)

    group_rows = []
    for keys, grp in pairs.groupby(["method", "layer_id"], dropna=False):
        method, layer_id = keys
        row = {"method": method, "layer_id": layer_id}
        _add_mean_and_median_metrics(row, grp)
        group_rows.append(row)
    pd.DataFrame(group_rows).to_csv(output_dir / "method_metrics_by_layer.csv", index=False)

    sbt_rows = []
    for keys, grp in pairs.groupby(["method", "sbt_class"], dropna=False):
        method, sbt = keys
        row = {"method": method, "sbt_class": sbt}
        _add_mean_and_median_metrics(row, grp)
        sbt_rows.append(row)
    pd.DataFrame(sbt_rows).to_csv(output_dir / "method_metrics_by_sbt.csv", index=False)

    ci_rows = []
    vae_rounds = validation_dir / "validation_rounds.csv"
    if vae_rounds.exists():
        vr = pd.read_csv(vae_rounds).rename(columns={
            "Coverage_+/-1sigma": "Coverage_pm1sigma",
            "Coverage_±1.0σ": "Coverage_pm1sigma",
            "Coverage_±2.0σ": "Coverage_pm2sigma",
        })
        ci_rows.extend(_ci_summary(vr, vae_method))
    sgs_rounds = benchmark_dir / "basic_sgs_rounds_ln_qc.csv"
    if sgs_rounds.exists():
        ci_rows.extend(_ci_summary(pd.read_csv(sgs_rounds), "Basic SGS"))
    pd.DataFrame(ci_rows).to_csv(output_dir / "round_metric_ci95.csv", index=False)

    _write_reliability(pairs, output_dir)
    _write_residual_variogram(pairs, output_dir)
    _plot_scatter(pairs, fig_dir)
    _plot_reliability(output_dir / "reliability_curve.csv", fig_dir)
    _plot_residual_variogram(output_dir / "spatial_residual_variogram.csv", fig_dir)
    _plot_profile_examples(pairs, fig_dir)


def _write_common_support_metrics(pairs: pd.DataFrame, output_dir: Path) -> None:
    methods = [str(m) for m in pairs["method"].dropna().unique()]
    geo_methods = [m for m in methods if m != "Basic SGS"]
    if not geo_methods or "Basic SGS" not in methods:
        return
    geo_method = geo_methods[0]
    key_cols = ["round", "cpt_id", "z"]
    vae = pairs[pairs["method"] == geo_method].copy()
    sgs = pairs[pairs["method"] == "Basic SGS"].copy()
    metric_cols = ["layer_id", "sbt_class", "ln_qc_obs", "ln_qc_pred", "ln_qc_pred_median", "pred_std"]
    keep_cols = key_cols + [c for c in metric_cols if c in vae.columns and c in sgs.columns]
    merged = vae[keep_cols].merge(
        sgs[keep_cols],
        on=key_cols,
        suffixes=("_geovae", "_sgs"),
        how="inner",
    )
    if merged.empty:
        return
    rows = []
    rows.append({
        "method": geo_method,
        **metric_dict(merged["ln_qc_obs_geovae"], merged["ln_qc_pred_geovae"], merged["pred_std_geovae"]),
        **(median_metric_dict(merged["ln_qc_obs_geovae"], merged["ln_qc_pred_median_geovae"], merged["pred_std_geovae"])
           if "ln_qc_pred_median_geovae" in merged else {}),
    })
    rows.append({
        "method": "Basic SGS",
        **metric_dict(merged["ln_qc_obs_sgs"], merged["ln_qc_pred_sgs"], merged["pred_std_sgs"]),
        **(median_metric_dict(merged["ln_qc_obs_sgs"], merged["ln_qc_pred_median_sgs"], merged["pred_std_sgs"])
           if "ln_qc_pred_median_sgs" in merged else {}),
    })
    pd.DataFrame(rows).to_csv(output_dir / "method_metrics_common_support.csv", index=False)

    layer_rows = []
    for layer_id, grp in merged.groupby("layer_id_geovae", dropna=False):
        layer_rows.append({
            "method": geo_method, "layer_id": layer_id,
            **metric_dict(grp["ln_qc_obs_geovae"], grp["ln_qc_pred_geovae"], grp["pred_std_geovae"]),
            **(median_metric_dict(grp["ln_qc_obs_geovae"], grp["ln_qc_pred_median_geovae"], grp["pred_std_geovae"])
               if "ln_qc_pred_median_geovae" in grp else {}),
        })
        layer_rows.append({
            "method": "Basic SGS", "layer_id": layer_id,
            **metric_dict(grp["ln_qc_obs_sgs"], grp["ln_qc_pred_sgs"], grp["pred_std_sgs"]),
            **(median_metric_dict(grp["ln_qc_obs_sgs"], grp["ln_qc_pred_median_sgs"], grp["pred_std_sgs"])
               if "ln_qc_pred_median_sgs" in grp else {}),
        })
    pd.DataFrame(layer_rows).to_csv(output_dir / "method_metrics_common_support_by_layer.csv", index=False)


def _write_reliability(pairs: pd.DataFrame, output_dir: Path) -> None:
    rows = []
    nominals = np.array([0.50, 0.60, 0.68, 0.80, 0.90, 0.95])
    for method, grp in pairs.groupby("method"):
        err = (grp["ln_qc_pred"] - grp["ln_qc_obs"]).to_numpy(float)
        std = np.clip(grp["pred_std"].to_numpy(float), 1e-9, None)
        mask = np.isfinite(err) & np.isfinite(std)
        err = np.abs(err[mask])
        std = std[mask]
        for nominal in nominals:
            z = norm.ppf((1.0 + nominal) / 2.0)
            rows.append({
                "method": method,
                "nominal_coverage": float(nominal),
                "observed_coverage": float(np.mean(err <= z * std)) if err.size else np.nan,
                "z_multiplier": float(z),
                "N": int(err.size),
            })
    pd.DataFrame(rows).to_csv(output_dir / "reliability_curve.csv", index=False)


def _write_residual_variogram(pairs: pd.DataFrame, output_dir: Path, max_pairs: int = 120000) -> None:
    rows = []
    rng = np.random.default_rng(12345)
    for method, grp in pairs.groupby("method"):
        g = grp[np.isfinite(grp["ln_qc_pred"]) & np.isfinite(grp["ln_qc_obs"])].copy()
        if g.shape[0] < 20:
            continue
        xy = g[["x", "y"]].to_numpy(float)
        residual = (g["ln_qc_pred"] - g["ln_qc_obs"]).to_numpy(float)
        n = residual.size
        m = min(max_pairs, max(1000, n * 20))
        a = rng.integers(0, n, size=m)
        b = rng.integers(0, n, size=m)
        keep = a != b
        a = a[keep]
        b = b[keep]
        h = np.hypot(xy[a, 0] - xy[b, 0], xy[a, 1] - xy[b, 1])
        gamma = 0.5 * (residual[a] - residual[b]) ** 2
        keep = np.isfinite(h) & np.isfinite(gamma) & (h > 0)
        h = h[keep]
        gamma = gamma[keep]
        if h.size < 20:
            continue
        edges = np.quantile(h, np.linspace(0, 1, 13))
        edges = np.unique(edges)
        for lo, hi in zip(edges[:-1], edges[1:]):
            msk = (h >= lo) & (h <= hi)
            if np.sum(msk) < 5:
                continue
            rows.append({
                "method": method,
                "lag_min": float(lo),
                "lag_max": float(hi),
                "lag_center": float(np.median(h[msk])),
                "semivariance": float(np.mean(gamma[msk])),
                "N_pairs": int(np.sum(msk)),
            })
    pd.DataFrame(rows).to_csv(output_dir / "spatial_residual_variogram.csv", index=False)


def _plot_scatter(pairs: pd.DataFrame, fig_dir: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=180)
    for method, grp in pairs.groupby("method"):
        ax.scatter(grp["ln_qc_obs"], grp["ln_qc_pred"], s=9, alpha=0.35, label=method)
    vals = pd.concat([pairs["ln_qc_obs"], pairs["ln_qc_pred"]]).dropna()
    lo, hi = float(vals.min()), float(vals.max())
    ax.plot([lo, hi], [lo, hi], color="black", lw=1.0)
    ax.set_xlabel("Observed ln(qc)")
    ax.set_ylabel("Predicted ln(qc)")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "observed_vs_predicted_scatter.png")
    plt.close(fig)


def _plot_reliability(path: Path, fig_dir: Path) -> None:
    import matplotlib.pyplot as plt

    if not path.exists():
        return
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(5.8, 5.2), dpi=180)
    for method, grp in df.groupby("method"):
        ax.plot(grp["nominal_coverage"], grp["observed_coverage"], marker="o", label=method)
    ax.plot([0.45, 1.0], [0.45, 1.0], color="black", lw=1.0)
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("Nominal interval coverage")
    ax.set_ylabel("Observed coverage")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "reliability_diagram.png")
    plt.close(fig)


def _plot_residual_variogram(path: Path, fig_dir: Path) -> None:
    import matplotlib.pyplot as plt

    if not path.exists():
        return
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=180)
    for method, grp in df.groupby("method"):
        ax.plot(grp["lag_center"], grp["semivariance"], marker="o", label=method)
    ax.set_xlabel("Horizontal lag distance")
    ax.set_ylabel("Residual semivariance")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "spatial_residual_variogram.png")
    plt.close(fig)


def _plot_profile_examples(pairs: pd.DataFrame, fig_dir: Path, max_profiles: int = 4) -> None:
    import matplotlib.pyplot as plt

    geo_methods = [m for m in pairs["method"].dropna().unique() if str(m) != "Basic SGS"]
    target_method = geo_methods[0] if geo_methods else None
    vae = pairs[pairs["method"] == target_method].copy() if target_method is not None else pairs.iloc[0:0].copy()
    if vae.empty:
        vae = pairs.copy()
    groups = list(vae.groupby(["round", "cpt_id"]))
    if not groups:
        return
    groups = groups[:max_profiles]
    ncols = min(2, len(groups))
    nrows = int(np.ceil(len(groups) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(8.0, 4.1 * nrows), dpi=240, sharey=False, squeeze=False)
    axes_flat = axes.ravel()
    for ax, ((round_id, cpt_id), grp) in zip(axes_flat, groups):
        grp = grp.sort_values("z")
        obs = grp["ln_qc_obs"].to_numpy(float)
        pred = grp["ln_qc_pred"].to_numpy(float)
        median = grp["ln_qc_pred_median"].to_numpy(float) if "ln_qc_pred_median" in grp else None
        std = grp["pred_std"].to_numpy(float)
        z = grp["z"].to_numpy(float)
        ax.plot(obs, z, color="black", lw=1.6, label="Observed")
        ax.plot(pred, z, color="#1f77b4", lw=1.7, label="Predicted mean")
        if median is not None:
            ax.plot(median, z, color="#ff7f0e", lw=1.5, ls="--", label="Predicted median")
        ax.fill_betweenx(z, pred - std, pred + std, color="#1f77b4", alpha=0.20, label="+/-1 std")
        ax.set_title(f"{cpt_id} (round {round_id})", fontsize=12)
        ax.set_xlabel("ln(qc)", fontsize=11)
        ax.set_ylabel("Elevation z", fontsize=11)
        ax.tick_params(labelsize=10)
        ax.grid(True, alpha=0.22)
    for ax in axes_flat[len(groups):]:
        ax.axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=4, fontsize=10)
    fig.tight_layout(rect=(0.0, 0.07, 1.0, 1.0))
    fig.savefig(fig_dir / "heldout_profile_examples.png", bbox_inches="tight")
    plt.close(fig)


def run_quick_sensitivity(meta: dict, interfaces: list[str], num_layers: int,
                          cpt_map: dict[str, pd.DataFrame], output_dir: str | Path,
                          profile_points=(96, 128, 160), latent_dims=(6, 8, 12),
                          epochs_tune: int = 40) -> str:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hull = None
    pts = []
    for rec in meta.values():
        x, y = rec.get("x"), rec.get("y")
        if x is not None and y is not None and np.isfinite(x) and np.isfinite(y):
            pts.append((float(x), float(y)))
    if len(pts) >= 3:
        hull = core.convex_hull(np.asarray(pts, dtype=float))
    rows = []
    for p in profile_points:
        for ld in latent_dims:
            cfg = {
                "LAYER_PROFILE_POINTS": int(p),
                "LATENT_DIM": int(ld),
                "VAE_HIDDEN": int(core.VAE_HIDDEN),
                "KL_WEIGHT": float(core.KL_WEIGHT),
                "GP_NOISE_LEVEL": float(core.GP_NOISE_LEVEL),
            }
            start = time.perf_counter()
            score = core.quick_score(meta, interfaces, num_layers, cpt_map, cfg, hull, core.HULL_INNER_MARGIN,
                                     epochs_tune=epochs_tune)
            elapsed = time.perf_counter() - start
            rows.append({"LAYER_PROFILE_POINTS": int(p), "LATENT_DIM": int(ld),
                         "quick_cv_mse": float(score), "elapsed_s": elapsed})
            print(f"[SENS] P={p}, latent={ld}: quick_cv_mse={score:.5f}, elapsed={elapsed:.1f}s")
    df = pd.DataFrame(rows)
    path = output_dir / "sensitivity_profile_points_latent_dim.csv"
    df.to_csv(path, index=False)
    try:
        _plot_sensitivity(path, output_dir / "figures")
    except Exception:
        pass
    return str(path)


def _plot_sensitivity(path: Path, fig_dir: Path) -> None:
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=180)
    for ld, grp in df.groupby("LATENT_DIM"):
        grp = grp.sort_values("LAYER_PROFILE_POINTS")
        ax.plot(grp["LAYER_PROFILE_POINTS"], grp["quick_cv_mse"], marker="o", label=f"latent={ld}")
    ax.set_xlabel("Profile resampling points P")
    ax.set_ylabel("Quick CV MSE in normal-score profile space")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "sensitivity_profile_points_latent_dim.png")
    plt.close(fig)


def write_run_manifest(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
