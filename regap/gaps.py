from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch

def compute_causal_gap_hours(observed: np.ndarray) -> np.ndarray:


    T, N = observed.shape
    gap = np.zeros((T, N), dtype=np.float32)
    running = np.zeros(N, dtype=np.float32)
    for t in range(T):
        gap[t] = running
        running = np.where(observed[t], 0.0, running + 1.0).astype(np.float32)
    return gap

def build_real_gap_extension_array(observed: np.ndarray, seq_len: int) -> np.ndarray:


    causal_gap = compute_causal_gap_hours(observed)
    T, N = observed.shape
    gap_extension = np.zeros((T, N), dtype=np.float32)
    gap_extension[seq_len:] = causal_gap[: T - seq_len]
    gap_extension[:seq_len] = causal_gap[0]
    return gap_extension


def compute_alpha(gap_log: torch.Tensor, neighbor_frac: torch.Tensor, gap_log_threshold: float, gap_log_scale: float,
                      neighbor_threshold: float, neighbor_scale: float) -> torch.Tensor:
    gap_term = (gap_log - gap_log_threshold) / gap_log_scale
    neighbor_term = (neighbor_threshold - neighbor_frac) / neighbor_scale
    return torch.sigmoid(gap_term + neighbor_term)

def build_scenario_gap_extension(observed: np.ndarray, scenario_mask: np.ndarray, test_start_idx: int, seq_len: int) -> np.ndarray:


    T, N = observed.shape
    observed_combined = observed.copy()
    abs_slice = slice(test_start_idx, test_start_idx + scenario_mask.shape[0])
    observed_combined[abs_slice][scenario_mask] = False
    causal_gap = compute_causal_gap_hours(observed_combined)
    gap_extension = np.zeros((T, N), dtype=np.float32)
    gap_extension[seq_len:] = causal_gap[: T - seq_len]
    gap_extension[:seq_len] = causal_gap[0]
    return gap_extension
