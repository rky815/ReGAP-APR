from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch

import json
from .data import haversine_km

def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_idw_baseline_array(df_raw: pd.DataFrame, codes: list[str], times: np.ndarray, train_end: pd.Timestamp):


    code_to_idx = {c: i for i, c in enumerate(codes)}
    time_to_idx = {pd.Timestamp(t): i for i, t in enumerate(times)}
    num_nodes = len(codes)

    pm25 = np.full((len(times), num_nodes), np.nan, dtype=np.float32)
    observed = np.zeros((len(times), num_nodes), dtype=bool)
    for row in df_raw.itertuples(index=False):
        ti = time_to_idx[pd.Timestamp(row.Time)]
        ni = code_to_idx[row.Code]
        pm25[ti, ni] = float(row.PM2p5) if pd.notna(row.PM2p5) else np.nan
        observed[ti, ni] = bool(row.PM2p5_observed_mask)

    coords = df_raw[["Code", "Lat", "Lon"]].drop_duplicates("Code").set_index("Code").loc[codes].to_numpy(dtype=np.float64)
    lat = coords[:, 0][:, None]
    lon = coords[:, 1][:, None]
    dist = haversine_km(lat, lon, lat.T, lon.T)
    np.fill_diagonal(dist, np.inf)
    weight_base = 1.0 / np.power(dist, 2)

    train_mask_time = np.array(times, dtype="datetime64[ns]") <= train_end.to_datetime64()
    station_fallback = np.nanmedian(np.where(observed[train_mask_time], pm25[train_mask_time], np.nan), axis=0)
    global_fallback = float(np.nanmedian(station_fallback))
    station_fallback = np.where(np.isnan(station_fallback), global_fallback, station_fallback).astype(np.float32)

    pm25_nonan = np.nan_to_num(pm25, nan=0.0)
    n_t = len(times)
    baseline = np.empty((n_t, num_nodes), dtype=np.float32)
    no_neighbor_flag = np.zeros((n_t, num_nodes), dtype=bool)
    neighbor_frac = np.zeros((n_t, num_nodes), dtype=np.float32)
    for t in range(n_t):
        avail = observed[t]
        n_avail = int(avail.sum())

        neighbor_frac[t] = (n_avail - avail.astype(np.float32)) / (num_nodes - 1)
        if not avail.any():
            baseline[t] = station_fallback
            no_neighbor_flag[t] = True
            continue
        w = weight_base[:, avail]
        vals = pm25_nonan[t, avail]
        numer = w @ vals
        denom = w.sum(axis=1)
        no_nb = denom <= 1e-12
        baseline[t] = np.where(no_nb, station_fallback, numer / np.where(no_nb, 1.0, denom))
        no_neighbor_flag[t] = no_nb

    return baseline, no_neighbor_flag, neighbor_frac


def masked_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    valid = mask > 0.5
    pred = pred[valid]
    target = target[valid]
    mae = float(np.mean(np.abs(pred - target)))
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
    denom = np.sum((target - target.mean()) ** 2)
    r2 = float(1.0 - np.sum((target - pred) ** 2) / denom) if denom > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2, "n": int(valid.sum())}

def build_scenario_baseline(pm25_raw, observed, scenario_mask, test_start_idx, weight_base, station_fallback):


    n_t, n_s = scenario_mask.shape
    observed_masked = observed.copy()
    pm25_masked = np.nan_to_num(pm25_raw, nan=0.0).copy()
    abs_slice = slice(test_start_idx, test_start_idx + n_t)
    observed_masked[abs_slice][scenario_mask] = False
    pm25_masked[abs_slice][scenario_mask] = 0.0

    window_obs = observed_masked[abs_slice]
    window_pm25 = pm25_masked[abs_slice]
    baseline = np.empty((n_t, n_s), dtype=np.float32)
    for t in range(n_t):
        avail = window_obs[t]
        if not avail.any():
            baseline[t] = station_fallback
            continue
        w = weight_base[:, avail]
        vals = window_pm25[t, avail]
        numer = w @ vals
        denom = w.sum(axis=1)
        no_nb = denom <= 1e-12
        baseline[t] = np.where(no_nb, station_fallback, numer / np.where(no_nb, 1.0, denom))
    return baseline
