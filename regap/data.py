from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch

TARGET = "PM2p5"


CONTINUOUS_COLS = [
    "PM2p5",
    "PM10",
    "O3_1h",
    "NO2",
    "CO",
    "SO2",
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "wind_direction",
]


MASK_COLS = [
    "PM2p5_observed_mask",
    "PM10_observed_mask",
    "O3_1h_observed_mask",
    "NO2_observed_mask",
    "CO_observed_mask",
    "SO2_observed_mask",
    "temperature_observed_mask",
    "humidity_observed_mask",
    "pressure_observed_mask",
    "wind_speed_observed_mask",
    "wind_direction_observed_mask",
]


STATIC_COLS = ["Lat", "Lon"]


RELIABILITY_COLS = [
    "station_missing_rate",
    "station_pm25_missing_rate",
    "station_avg_pm25_gap",
    "station_max_pm25_gap",
]


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return r * c


def bearing_deg(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlon = lon2 - lon1
    y = np.sin(dlon) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    brng = (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0
    return brng


def build_graph_geometry(coords: np.ndarray, k: int, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat = coords[:, 0][:, None]
    lon = coords[:, 1][:, None]
    dist = haversine_km(lat, lon, lat.T, lon.T)
    bearing = bearing_deg(lat, lon, lat.T, lon.T)
    n = dist.shape[0]
    adj = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        nn_idx = np.argsort(dist[i])[1 : k + 1]
        weights = np.exp(-(dist[i, nn_idx] ** 2) / (sigma ** 2))
        adj[i, nn_idx] = weights
    adj = np.maximum(adj, adj.T)
    np.fill_diagonal(adj, 1.0)
    deg = adj.sum(axis=1, keepdims=True)
    adj = adj / np.clip(deg, 1e-8, None)
    return adj.astype(np.float32), bearing.astype(np.float32), dist.astype(np.float32)


def compute_stats(df: pd.DataFrame, train_end: pd.Timestamp) -> dict[str, dict[str, float]]:
    stats = {}
    train_df = df[df["Time"] <= train_end]
    for col in CONTINUOUS_COLS + STATIC_COLS:
        s = train_df[col].dropna()
        mean = float(s.mean())
        std = float(s.std())
        if not math.isfinite(std) or std == 0.0:
            std = 1.0
        stats[col] = {"mean": mean, "std": std}
    return stats


def apply_stats(df: pd.DataFrame, stats: dict[str, dict[str, float]]) -> pd.DataFrame:
    out = df.copy()
    for col, v in stats.items():
        out[col] = (out[col] - v["mean"]) / v["std"]
    return out


def gap_lengths(mask: pd.Series) -> list[int]:
    miss = (~mask.astype(bool)).to_numpy()
    lengths = []
    current = 0
    for flag in miss:
        if flag:
            current += 1
        elif current > 0:
            lengths.append(current)
            current = 0
    if current > 0:
        lengths.append(current)
    return lengths


def build_reliability(df: pd.DataFrame, train_end: pd.Timestamp) -> pd.DataFrame:
    df = df[df["Time"] <= train_end].copy()
    rows = []
    cov_mask_cols = [f"{c}_observed_mask" for c in ["PM10", "O3_1h", "NO2", "CO", "SO2", "temperature", "humidity", "pressure", "wind_speed", "wind_direction"]]
    for code, g in df.groupby("Code", sort=True):
        pm25_mask = g["PM2p5_observed_mask"].astype(bool)
        gaps = gap_lengths(pm25_mask)
        rows.append(
            {
                "Code": code,
                "station_missing_rate": 1.0 - g[cov_mask_cols].mean(axis=1).mean(),
                "station_pm25_missing_rate": 1.0 - pm25_mask.mean(),
                "station_avg_pm25_gap": float(np.mean(gaps)) if gaps else 0.0,
                "station_max_pm25_gap": float(np.max(gaps)) if gaps else 0.0,
            }
        )
    out = pd.DataFrame(rows).sort_values("Code")
    for col in RELIABILITY_COLS:
        std = out[col].std()
        out[col] = (out[col] - out[col].mean()) / std if pd.notna(std) and std > 0 else 0.0
    return out


def build_arrays(df_raw: pd.DataFrame, df_norm: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    codes = sorted(df_raw["Code"].unique().tolist())
    times = sorted(pd.Timestamp(t) for t in df_raw["Time"].unique().tolist())
    num_t = len(times)
    num_n = len(codes)
    code_to_idx = {c: i for i, c in enumerate(codes)}
    time_to_idx = {pd.Timestamp(t): i for i, t in enumerate(times)}
    feat_dim = len(CONTINUOUS_COLS) + len(MASK_COLS) + len(STATIC_COLS)

    features = np.zeros((num_t, num_n, feat_dim), dtype=np.float32)
    aux_raw = np.zeros((num_t, num_n, 2), dtype=np.float32)
    target = np.full((num_t, num_n), np.nan, dtype=np.float32)
    mask = np.zeros((num_t, num_n), dtype=np.float32)
    static_map = df_norm[["Code", "Lat", "Lon"]].drop_duplicates("Code").set_index("Code").loc[codes].to_numpy(dtype=np.float32)

    for row_raw, row_norm in zip(df_raw.itertuples(index=False), df_norm.itertuples(index=False)):
        ti = time_to_idx[pd.Timestamp(row_raw.Time)]
        ni = code_to_idx[row_raw.Code]
        dynamic = np.array([getattr(row_norm, c) for c in CONTINUOUS_COLS], dtype=np.float32)
        dynamic = np.nan_to_num(dynamic, nan=0.0)
        masks = np.array([getattr(row_raw, c) for c in MASK_COLS], dtype=np.float32)
        static = static_map[ni]
        features[ti, ni] = np.concatenate([dynamic, masks, static])
        aux_raw[ti, ni, 0] = float(getattr(row_raw, "wind_speed"))
        aux_raw[ti, ni, 1] = float(getattr(row_raw, "wind_direction"))
        target[ti, ni] = getattr(row_raw, TARGET)
        mask[ti, ni] = getattr(row_raw, "PM2p5_observed_mask")

    return features, aux_raw, target, mask, codes, np.array(times, dtype="datetime64[ns]")


def split_indices(times: np.ndarray, seq_len: int, train_end: str, val_end: str) -> tuple[list[int], list[int], list[int]]:
    train_end_ts = np.datetime64(train_end)
    val_end_ts = np.datetime64(val_end)
    train_idx, val_idx, test_idx = [], [], []
    for t in range(seq_len, len(times)):
        ts = times[t]
        if ts <= train_end_ts:
            train_idx.append(t)
        elif ts <= val_end_ts:
            val_idx.append(t)
        else:
            test_idx.append(t)
    return train_idx, val_idx, test_idx
