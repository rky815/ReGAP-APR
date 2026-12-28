"""Input preparation and two evaluations of each frozen ReGAP checkpoint."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from regap.data import (
    CONTINUOUS_COLS, MASK_COLS, RELIABILITY_COLS, apply_stats, build_arrays,
    build_graph_geometry, build_reliability, compute_stats, haversine_km,
)
from regap.gaps import compute_alpha
from regap.model import GAP_BUCKET_BOUNDARIES, ReGAP

from .protocol import (
    MANIFEST, SEEDS, STATIONS, TEST_HOURS, TEST_START, WINDOW, read_json, window_indices,
)

CHANNELS = len(CONTINUOUS_COLS)
WEIGHTS = read_json(Path(__file__).resolve().parents[1] / "checkpoints" / "manifest.json")["entries"]


def check_inputs(data, configs, checkpoints):
    """Verify the actual panel and model assets, including when supplied elsewhere."""
    if not data.is_file():
        raise FileNotFoundError(f"Missing {data}. Run scripts/prepare_inputs.py first.")
    if tuple(r["seed"] for r in WEIGHTS) != SEEDS:
        raise ValueError("Checkpoint manifest does not cover the five APR seeds in order.")
    assets = []
    for entry in WEIGHTS:
        prefix = f"seed{entry['seed']}"
        cfg_path = configs / f"{prefix}.json"
        model_path = checkpoints / prefix / "best_model.pt"
        meta_path = checkpoints / prefix / "metrics.json"
        if not model_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"Missing {prefix} files. Restore the packaged files and run scripts/verify_weights.py.")
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != entry["weights_sha256"]:
            raise ValueError(f"{prefix}: different checkpoint.")
        # A text checkout may use CRLF line endings.
        cfg_bytes = cfg_path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(cfg_bytes).hexdigest() != entry["config_sha256"]:
            raise ValueError(f"{prefix}: different training configuration.")
        cfg = read_json(cfg_path)
        meta_bytes = meta_path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(meta_bytes).hexdigest() != entry["metadata_sha256"]:
            raise ValueError(f"{prefix}: different checkpoint metadata.")
        meta = read_json(meta_path)
        if (cfg["seed"] != entry["seed"] or cfg["seq_len"] != WINDOW
                or meta["best_epoch"] != entry["best_epoch"]
                or meta["gap_bucket_boundaries"] != GAP_BUCKET_BOUNDARIES
                or meta["t_value_mean"] != 32.751773834228516
                or meta["t_value_std"] != 30.503448486328125):
            raise ValueError(f"{prefix}: unexpected inference metadata.")
        assets.append((cfg, meta, model_path))
    with data.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MANIFEST["dataset_sha256"]:
            raise ValueError("Expected the exact uncompressed observations.csv for the APR evaluation.")
    return assets


@dataclass
class Panel:
    features: np.ndarray
    wind: np.ndarray
    observed: np.ndarray
    truth: np.ndarray
    codes: list
    times: np.ndarray
    weights: np.ndarray
    fallback: np.ndarray
    graph: dict


def load_panel(path, cfg):
    """Use the original training statistics and retain one day of pre-test context."""
    if (CHANNELS != 11 or CONTINUOUS_COLS[0] != "PM2p5"
            or CONTINUOUS_COLS[-2:] != ["wind_speed", "wind_direction"]
            or MASK_COLS != [f"{c}_observed_mask" for c in CONTINUOUS_COLS]):
        raise ValueError("Unexpected ReGAP feature order.")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame["Time"] = pd.to_datetime(frame["Time"])
    train_end = pd.Timestamp(cfg["split"]["train_end"])
    norm = apply_stats(frame, compute_stats(frame, train_end))
    features, wind, target, flags, codes, times = build_arrays(frame, norm)
    hours = np.arange(np.datetime64("2024-01-01T00"), np.datetime64("2025-01-01T00"),
                      np.timedelta64(1, "h"))
    if (len(codes) != STATIONS or len(frame) != len(hours) * STATIONS
            or frame.duplicated(["Code", "Time"]).any() or not np.array_equal(times, hours)
            or len(times) - TEST_START != TEST_HOURS):
        raise ValueError("Expected the complete 2024 station-hour grid.")
    observed = flags.astype(bool)
    if not np.array_equal(np.isfinite(target), observed):
        raise ValueError("PM2.5 availability does not match the raw observation flags.")
    coords = (frame[["Code", "Lat", "Lon"]].drop_duplicates("Code").set_index("Code")
              .loc[codes].to_numpy(dtype=np.float32))
    adj, bearing, distances = build_graph_geometry(coords, cfg["graph_k"], cfg["graph_sigma_km"])
    reliability = (build_reliability(frame, train_end).set_index("Code").loc[codes]
                   [RELIABILITY_COLS].to_numpy(dtype=np.float32))
    graph = dict(adjacency=adj, bearing=bearing, distance_km=distances, reliability=reliability)

    # IDW in the frozen evaluator casts the float32 station coordinates back to float64.
    lat, lon = coords.astype(np.float64).T
    dist = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    np.fill_diagonal(dist, np.inf)
    weights = 1.0 / np.power(dist, 2)
    train = times <= train_end.to_datetime64()
    medians = np.nanmedian(np.where(observed[train], target[train], np.nan), axis=0)
    fallback = np.where(np.isnan(medians), np.nanmedian(medians), medians).astype(np.float32)

    context = slice(TEST_START - WINDOW, None)
    features = features[context].copy()
    real = features[:, :, CHANNELS:2 * CHANNELS].astype(bool)
    # Remove prefilled dynamically missing values *after* training-set normalization.
    features[:, :, :CHANNELS] = np.where(real, features[:, :, :CHANNELS], 0.0)
    wind = np.where(real[:, :, -2:], wind[context], 0.0)
    if not np.isfinite(features).all() or not np.isfinite(wind).all():
        raise ValueError("Non-finite input after masking.")
    pad = features[:1].copy()
    pad[:, :, :2 * CHANNELS] = 0  # Static station coordinates remain.
    return Panel(
        np.concatenate([features, pad]), np.concatenate([wind, np.zeros_like(wind[:1])]),
        observed[TEST_START:].copy(), target[TEST_START:].copy(), codes, times[TEST_START:],
        weights, fallback, graph,
    )


def load_models(assets, panel, device):
    graph = {name: torch.as_tensor(array, device=device) for name, array in panel.graph.items()}
    models = []
    for cfg, meta, path in assets:
        model = ReGAP(
            input_dim=panel.features.shape[-1], hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"], dropout=cfg["dropout"], **graph,
            mask_start_idx=CHANNELS, mask_dim=CHANNELS, propagation_mode=cfg["propagation_mode"],
            alpha=cfg["wind_alpha"], initial_missing_mix=cfg["initial_missing_mix"],
            fixed_missing_mix=cfg.get("fixed_missing_mix"), gap_bucket_boundaries=GAP_BUCKET_BOUNDARIES,
            t_value_mean=meta["t_value_mean"], t_value_std=meta["t_value_std"],
        ).to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
        models.append(model.eval())
    return models


@dataclass
class Inputs:
    features: np.ndarray
    wind: np.ndarray
    values: np.ndarray
    visible: np.ndarray
    anchor: np.ndarray
    fraction: np.ndarray


def prepare(panel, hidden):
    """Mask all held-out PM2.5 before any window or current-hour feature is formed."""
    visible = panel.observed & ~hidden
    values = np.where(visible, panel.truth, 0.0).astype(np.float32)
    features = panel.features.copy()
    test = features[WINDOW:-1]
    test[:, :, 0][~visible] = 0
    test[:, :, CHANNELS][~visible] = 0
    if not np.array_equal(test[:, :, CHANNELS].astype(bool), visible):
        raise ValueError("Window observations and visible current-hour values disagree.")
    denominator = visible.astype(float) @ panel.weights.T
    anchor = np.divide(
        values @ panel.weights.T, denominator,
        out=np.broadcast_to(panel.fallback, values.shape).astype(float),
        where=denominator > 1e-12,
    ).astype(np.float32)
    count = visible.sum(axis=1, keepdims=True).astype(np.float32)
    fraction = (count - visible.astype(np.float32)) / (visible.shape[1] - 1)
    return Inputs(features, panel.wind, values, visible.astype(np.float32), anchor, fraction)


@torch.inference_mode()
def predict(inputs, models, cfg, device, batch_size=32, hours=None):
    """Return [seed, requested test hour, station] after fusing directions per seed."""
    total = len(inputs.values)
    hours = np.arange(total) if hours is None else np.asarray(hours, dtype=np.int64)
    windows = window_indices(hours, total)
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    features, wind, values, visible, anchor, fraction = (
        torch.as_tensor(a, device=device) for a in (
            inputs.features, inputs.wind, inputs.values, inputs.visible, inputs.anchor, inputs.fraction
        )
    )
    directions = []
    for indices in windows:
        batches = []
        for start in range(0, len(hours), batch_size):
            batch = slice(start, start + batch_size)
            at = torch.as_tensor(hours[batch], device=device)
            idx = torch.as_tensor(indices[batch], device=device)
            x, aux = features[idx], wind[idx]
            # No gap extension beyond either directional window.
            gap = torch.zeros_like(values[at])
            estimates = []
            for model in models:
                residual, gap_log = model(x, aux, gap, values[at], visible[at])
                gate = compute_alpha(
                    gap_log, fraction[at], cfg["gap_log_alpha_threshold"],
                    cfg["gap_log_alpha_scale"], cfg["neighbor_alpha_threshold"],
                    cfg["neighbor_alpha_scale"],
                )
                estimates.append(anchor[at] + (1.0 - gate) * residual)
            batches.append(torch.stack(estimates).cpu().numpy())
        directions.append(np.concatenate(batches, axis=1).astype(np.float64))
    forward, backward = directions
    # The final test hour has no future at all. Its backward pass gets no vote.
    backward[:, hours == total - 1] = forward[:, hours == total - 1]
    fused = (forward + backward) * 0.5
    if not np.isfinite(fused).all():
        raise ValueError("Non-finite ReGAP prediction.")
    return fused
