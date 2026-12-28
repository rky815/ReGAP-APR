from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch

AIR_POLLUTANT_COLS = ["PM2p5", "PM10", "O3_1h", "NO2", "CO", "SO2"]


def apply_graph_feature_mask(
    features: np.ndarray,
    scenario_mask: np.ndarray,
    continuous_cols: list[str],
    mask_cols: list[str],
    test_start_idx: int,
    mode: str,
) -> np.ndarray:
    out = features.copy()
    abs_slice = slice(test_start_idx, test_start_idx + scenario_mask.shape[0])
    if mode == "pm25_only":
        cont_indices = [continuous_cols.index("PM2p5")]
        mask_indices = [len(continuous_cols) + mask_cols.index("PM2p5_observed_mask")]
    elif mode == "station_pollutants":
        cont_indices = [continuous_cols.index(col) for col in AIR_POLLUTANT_COLS]
        mask_indices = [len(continuous_cols) + mask_cols.index(f"{col}_observed_mask") for col in AIR_POLLUTANT_COLS]
    else:
        raise ValueError(f"Unknown scenario mode: {mode}")
    for idx in cont_indices + mask_indices:
        out[abs_slice, :, idx][scenario_mask] = 0.0
    return out

def build_scenario_t_value_arrays(pm25_raw, observed, scenario_mask, test_start_idx):
    n_t, n_s = scenario_mask.shape
    observed_masked = observed.copy()
    pm25_masked = np.nan_to_num(pm25_raw, nan=0.0).copy()
    abs_slice = slice(test_start_idx, test_start_idx + n_t)
    observed_masked[abs_slice][scenario_mask] = False
    pm25_masked[abs_slice][scenario_mask] = 0.0
    T, N = observed.shape
    t_value_full = np.zeros((T, N), dtype=np.float32)
    t_obs_full = np.zeros((T, N), dtype=np.float32)
    t_value_full[abs_slice] = pm25_masked[abs_slice]
    t_obs_full[abs_slice] = observed_masked[abs_slice].astype(np.float32)
    return t_value_full, t_obs_full
