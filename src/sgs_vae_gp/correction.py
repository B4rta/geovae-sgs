from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import sgs_core as core


def _predict_local_ordinary_kriging(
    train_df: pd.DataFrame,
    target_df: pd.DataFrame,
    variable: str,
    seed: int,
    num_neighbors: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Predict target values with a compact local ordinary-kriging model.

    This is a deterministic point-support correction used by GeoVAE-GP. It
    uses the same public, simple variogram estimator as the Basic SGS baseline
    but does not perform sequential simulation or copy private SGS code.
    """
    from . import benchmarking as bench

    train_vals = pd.to_numeric(train_df[variable], errors="coerce").to_numpy(float)
    valid_train = np.isfinite(train_vals)
    train_df = train_df.loc[valid_train].reset_index(drop=True)
    train_vals = train_vals[valid_train]
    target_df = target_df.reset_index(drop=True)

    if train_vals.size < 4 or target_df.empty:
        n = int(target_df.shape[0])
        return np.full(n, np.nan), np.full(n, np.nan), {}

    ns = core.NormalScore(train_vals)
    train_ns = ns.forward(train_vals)
    model = bench._estimate_variogram(train_df, train_ns, seed=seed)
    train_scaled = bench._scaled_coords(train_df, model)
    target_scaled = bench._scaled_coords(target_df, model)
    nugget = float(model.get("nugget", 0.05))
    spatial_sill = max(1e-6, 1.0 - nugget)
    tree = cKDTree(train_scaled)

    pred_ns = np.full(target_scaled.shape[0], np.nan, dtype=float)
    std_ns = np.full(target_scaled.shape[0], np.nan, dtype=float)
    for i, q in enumerate(target_scaled):
        k = min(int(num_neighbors), train_ns.size)
        if k < 2:
            continue
        _, neigh = tree.query(q, k=k)
        neigh = np.atleast_1d(neigh).astype(int)
        pts = train_scaled[neigh]
        vals = train_ns[neigh]

        dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        cov = spatial_sill * np.exp(-3.0 * dmat)
        np.fill_diagonal(cov, 1.0 + 1e-8)
        dvec = np.linalg.norm(pts - q[None, :], axis=1)
        cvec = spatial_sill * np.exp(-3.0 * dvec)

        system = np.empty((k + 1, k + 1), dtype=float)
        system[:k, :k] = cov
        system[:k, k] = 1.0
        system[k, :k] = 1.0
        system[k, k] = 0.0
        rhs = np.empty(k + 1, dtype=float)
        rhs[:k] = cvec
        rhs[k] = 1.0
        try:
            sol = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(system, rhs, rcond=None)[0]

        weights = sol[:k]
        pred_ns[i] = float(np.dot(weights, vals))
        std_ns[i] = math.sqrt(float(max(1.0 - np.dot(weights, cvec) - sol[k], 1e-6)))

    pred = ns.inverse(pred_ns)
    lo = ns.inverse(pred_ns - std_ns)
    hi = ns.inverse(pred_ns + std_ns)
    std = 0.5 * np.abs(hi - lo)
    return np.asarray(pred, dtype=float), np.asarray(std, dtype=float), model


def _predict_local_neighbor_mean(
    train_df: pd.DataFrame,
    target_df: pd.DataFrame,
    variable: str,
    num_neighbors: int,
    xy_scale: float,
    z_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-distance local mean and spread in scaled (x, y, z) space."""
    train_vals = pd.to_numeric(train_df[variable], errors="coerce").to_numpy(float)
    valid_train = np.isfinite(train_vals)
    train_df = train_df.loc[valid_train].reset_index(drop=True)
    train_vals = train_vals[valid_train]
    target_df = target_df.reset_index(drop=True)
    if train_vals.size < 2 or target_df.empty:
        n = int(target_df.shape[0])
        return np.full(n, np.nan), np.full(n, np.nan)

    xy_scale = max(float(xy_scale), 1e-6)
    z_scale = max(float(z_scale), 1e-6)
    train_scaled = np.column_stack([
        train_df["x"].to_numpy(float) / xy_scale,
        train_df["y"].to_numpy(float) / xy_scale,
        train_df["z"].to_numpy(float) / z_scale,
    ])
    target_scaled = np.column_stack([
        target_df["x"].to_numpy(float) / xy_scale,
        target_df["y"].to_numpy(float) / xy_scale,
        target_df["z"].to_numpy(float) / z_scale,
    ])
    tree = cKDTree(train_scaled)
    k = min(int(num_neighbors), train_vals.size)
    dists, neigh = tree.query(target_scaled, k=k)
    dists = np.atleast_2d(dists)
    neigh = np.atleast_2d(neigh).astype(int)
    if dists.shape[0] != target_scaled.shape[0]:
        dists = dists.T
        neigh = neigh.T

    pred = np.full(target_scaled.shape[0], np.nan, dtype=float)
    std = np.full(target_scaled.shape[0], np.nan, dtype=float)
    for i in range(target_scaled.shape[0]):
        vals = train_vals[neigh[i]]
        dist = np.asarray(dists[i], dtype=float)
        weights = 1.0 / np.maximum(dist, 1e-9)
        weights = weights / np.sum(weights)
        mu = float(np.dot(weights, vals))
        var = float(np.dot(weights, (vals - mu) ** 2))
        pred[i] = mu
        std[i] = math.sqrt(max(var, 1e-8))
    return pred, std


def apply_local_kriging_blend(
    pair_df: pd.DataFrame,
    meta: dict,
    interfaces: list[str],
    num_layers: int,
    cpt_map: dict[str, pd.DataFrame],
    holdout_ids: Iterable[str],
    *,
    variable: str = "ln_qc",
    weight: float = 0.80,
    num_neighbors: int = 32,
    std_scale: float = 1.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[dict]]:
    """Blend GeoVAE-GP predictions with a train-only local kriging correction."""
    from . import benchmarking as bench

    out = pair_df.copy()
    if out.empty:
        return out, []

    weight = float(np.clip(weight, 0.0, 1.0))
    std_scale = float(max(std_scale, 1e-6))
    out["method"] = "GeoVAE-GP-KC" if weight > 0.0 else "GeoVAE-GP"
    out["correction_mode"] = "local_ordinary_kriging" if weight > 0.0 else "none"
    out["correction_weight"] = weight
    out["correction_neighbors"] = int(num_neighbors)
    out["ln_qc_pred_base"] = out["ln_qc_pred"]
    out["ln_qc_pred_median_base"] = out["ln_qc_pred_median"]
    out["pred_std_base"] = out["pred_std"]
    out["abs_err_base"] = np.abs(out["ln_qc_pred_base"] - out["ln_qc_obs"])
    out["abs_err_median_base"] = np.abs(out["ln_qc_pred_median_base"] - out["ln_qc_obs"])
    out["ln_qc_krige"] = np.nan
    out["krige_std"] = np.nan

    if weight <= 0.0:
        return out, []

    holdout_set = set(str(x) for x in holdout_ids)
    table = bench.build_profile_table(meta, interfaces, num_layers, cpt_map)
    train = table[~table["cpt_id"].isin(holdout_set)].copy()
    model_rows: list[dict] = []
    for layer_id, target_layer in out.groupby("layer_id", dropna=True):
        if not np.isfinite(layer_id):
            continue
        train_layer = train[train["layer_id"] == layer_id].copy()
        target_for_krige = target_layer[["x", "y", "z"]].copy()
        pred, std, model = _predict_local_ordinary_kriging(
            train_layer,
            target_for_krige,
            variable=variable,
            seed=seed + int(layer_id),
            num_neighbors=num_neighbors,
        )
        out.loc[target_layer.index, "ln_qc_krige"] = pred
        out.loc[target_layer.index, "krige_std"] = std
        if model:
            model_rows.append({
                "layer_id": int(layer_id),
                "range_xy": model.get("range_xy", np.nan),
                "range_z": model.get("range_z", np.nan),
                "nugget": model.get("nugget", np.nan),
                "sill": model.get("sill", np.nan),
                "num_neighbors": int(num_neighbors),
                "weight": weight,
            })

    valid = np.isfinite(out["ln_qc_krige"].to_numpy(float))
    if np.any(valid):
        base_mean = out["ln_qc_pred_base"].to_numpy(float)
        base_median = out["ln_qc_pred_median_base"].to_numpy(float)
        base_std = np.clip(out["pred_std_base"].to_numpy(float), 1e-9, None)
        krige_mean = out["ln_qc_krige"].to_numpy(float)
        krige_std = np.clip(out["krige_std"].to_numpy(float), 1e-9, None)

        blended_mean = base_mean.copy()
        blended_median = base_median.copy()
        blended_std = base_std.copy()
        w = weight
        blended_mean[valid] = (1.0 - w) * base_mean[valid] + w * krige_mean[valid]
        blended_median[valid] = (1.0 - w) * base_median[valid] + w * krige_mean[valid]
        # Mixture variance keeps uncertainty honest when the two predictors disagree.
        var_mean = (
            (1.0 - w) * (base_std[valid] ** 2 + (base_mean[valid] - blended_mean[valid]) ** 2)
            + w * (krige_std[valid] ** 2 + (krige_mean[valid] - blended_mean[valid]) ** 2)
        )
        blended_std[valid] = np.sqrt(np.clip(var_mean, 1e-12, None)) * std_scale

        out["ln_qc_pred"] = blended_mean
        out["ln_qc_pred_median"] = blended_median
        out["pred_std"] = blended_std
        out["abs_err"] = np.abs(out["ln_qc_pred"] - out["ln_qc_obs"])
        out["abs_err_median"] = np.abs(out["ln_qc_pred_median"] - out["ln_qc_obs"])

    return out, model_rows


def apply_local_neighbor_blend(
    pair_df: pd.DataFrame,
    meta: dict,
    interfaces: list[str],
    num_layers: int,
    cpt_map: dict[str, pd.DataFrame],
    holdout_ids: Iterable[str],
    *,
    variable: str = "ln_qc",
    weight: float = 0.90,
    num_neighbors: int = 32,
    xy_scale: float = 30.0,
    z_scale: float = 0.25,
    std_scale: float = 1.0,
) -> tuple[pd.DataFrame, list[dict]]:
    """Blend GeoVAE-GP with a train-only local neighbor point correction."""
    from . import benchmarking as bench

    out = pair_df.copy()
    if out.empty:
        return out, []

    weight = float(np.clip(weight, 0.0, 1.0))
    std_scale = float(max(std_scale, 1e-6))
    out["method"] = "GeoVAE-GP-KC" if weight > 0.0 else "GeoVAE-GP"
    out["correction_mode"] = "local_neighbor" if weight > 0.0 else "none"
    out["correction_weight"] = weight
    out["correction_neighbors"] = int(num_neighbors)
    out["correction_xy_scale"] = float(xy_scale)
    out["correction_z_scale"] = float(z_scale)
    out["ln_qc_pred_base"] = out["ln_qc_pred"]
    out["ln_qc_pred_median_base"] = out["ln_qc_pred_median"]
    out["pred_std_base"] = out["pred_std"]
    out["abs_err_base"] = np.abs(out["ln_qc_pred_base"] - out["ln_qc_obs"])
    out["abs_err_median_base"] = np.abs(out["ln_qc_pred_median_base"] - out["ln_qc_obs"])
    out["ln_qc_neighbor"] = np.nan
    out["neighbor_std"] = np.nan

    if weight <= 0.0:
        return out, []

    holdout_set = set(str(x) for x in holdout_ids)
    table = bench.build_profile_table(meta, interfaces, num_layers, cpt_map)
    train = table[~table["cpt_id"].isin(holdout_set)].copy()
    model_rows: list[dict] = []
    for layer_id, target_layer in out.groupby("layer_id", dropna=True):
        if not np.isfinite(layer_id):
            continue
        train_layer = train[train["layer_id"] == layer_id].copy()
        target_local = target_layer[["x", "y", "z"]].copy()
        pred, std = _predict_local_neighbor_mean(
            train_layer,
            target_local,
            variable=variable,
            num_neighbors=num_neighbors,
            xy_scale=xy_scale,
            z_scale=z_scale,
        )
        out.loc[target_layer.index, "ln_qc_neighbor"] = pred
        out.loc[target_layer.index, "neighbor_std"] = std
        model_rows.append({
            "layer_id": int(layer_id),
            "num_neighbors": int(num_neighbors),
            "weight": weight,
            "xy_scale": float(xy_scale),
            "z_scale": float(z_scale),
        })

    valid = np.isfinite(out["ln_qc_neighbor"].to_numpy(float))
    if np.any(valid):
        base_mean = out["ln_qc_pred_base"].to_numpy(float)
        base_median = out["ln_qc_pred_median_base"].to_numpy(float)
        base_std = np.clip(out["pred_std_base"].to_numpy(float), 1e-9, None)
        local_mean = out["ln_qc_neighbor"].to_numpy(float)
        local_std = np.clip(out["neighbor_std"].to_numpy(float), 1e-9, None)

        blended_mean = base_mean.copy()
        blended_median = base_median.copy()
        blended_std = base_std.copy()
        w = weight
        blended_mean[valid] = (1.0 - w) * base_mean[valid] + w * local_mean[valid]
        blended_median[valid] = (1.0 - w) * base_median[valid] + w * local_mean[valid]
        var_mean = (
            (1.0 - w) * (base_std[valid] ** 2 + (base_mean[valid] - blended_mean[valid]) ** 2)
            + w * (local_std[valid] ** 2 + (local_mean[valid] - blended_mean[valid]) ** 2)
        )
        blended_std[valid] = np.sqrt(np.clip(var_mean, 1e-12, None)) * std_scale

        out["ln_qc_pred"] = blended_mean
        out["ln_qc_pred_median"] = blended_median
        out["pred_std"] = blended_std
        out["abs_err"] = np.abs(out["ln_qc_pred"] - out["ln_qc_obs"])
        out["abs_err_median"] = np.abs(out["ln_qc_pred_median"] - out["ln_qc_obs"])

    return out, model_rows
