from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch

import json
import random
from torch.utils.data import DataLoader
from .data import CONTINUOUS_COLS, MASK_COLS, RELIABILITY_COLS, build_arrays, build_graph_geometry, build_reliability, compute_stats, apply_stats, split_indices, haversine_km
from .anchor import build_idw_baseline_array, load_config, masked_metrics, build_scenario_baseline
from .gaps import compute_alpha, build_real_gap_extension_array, build_scenario_gap_extension
from .model import ReGAP, GraphWindowDataset, build_real_t_value_arrays, GAP_BUCKET_BOUNDARIES
from .masks import build_scenario_t_value_arrays
from .augmentation import generate_epoch_synthetic_mask, generate_fixed_validation_mask

DEFAULT_SEED = 20260331


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_neighbor_frac(observed_masked: np.ndarray) -> np.ndarray:
    n_avail = observed_masked.sum(axis=1, keepdims=True).astype(np.float32)
    num_nodes = observed_masked.shape[1]
    return (n_avail - observed_masked.astype(np.float32)) / (num_nodes - 1)


def build_epoch_train_arrays(
    features_static, target, real_observed, baseline_static, neighbor_frac_static, gap_extension_static,
    t_value_static, t_obs_static, train_end_idx, seq_len, num_nodes, mask_start_idx,
    weight_base, station_fallback, aug_cfg, epoch_rng,
):
    synthetic_hidden, long_durations = generate_epoch_synthetic_mask(
        t_total=train_end_idx, num_nodes=num_nodes, rng=epoch_rng,
        short_lengths=aug_cfg.get("short_lengths", [6, 12, 18, 24]),
        n_short_single_events=aug_cfg.get("n_short_single_events", 300),
        n_short_multi_events=aug_cfg.get("n_short_multi_events", 250),
        multi_frac_range=tuple(aug_cfg.get("multi_frac_range", [0.0, 0.5])),
        n_long_single_events=aug_cfg.get("n_long_single_events", 60),
        long_duration_range_h=tuple(aug_cfg.get("long_duration_range_h", [1.0, 750.0])),
        n_whole_station_events=aug_cfg.get("n_whole_station_events", 8),
        whole_station_coverage=aug_cfg.get("whole_station_coverage", 0.97),
    )

    features_epoch = features_static.copy()
    features_epoch[:train_end_idx, :, 0][synthetic_hidden] = 0.0
    features_epoch[:train_end_idx, :, mask_start_idx][synthetic_hidden] = 0.0

    train_observed = real_observed[:train_end_idx]
    baseline_train = build_scenario_baseline(target, real_observed, synthetic_hidden, 0, weight_base, station_fallback)
    gap_extension_train = build_scenario_gap_extension(real_observed, synthetic_hidden, 0, seq_len)[:train_end_idx]
    effective_observed_train = train_observed & ~synthetic_hidden
    neighbor_frac_train = compute_neighbor_frac(effective_observed_train)

    baseline_epoch = baseline_static.copy()
    neighbor_frac_epoch = neighbor_frac_static.copy()
    gap_extension_epoch = gap_extension_static.copy()
    baseline_epoch[:train_end_idx] = baseline_train
    neighbor_frac_epoch[:train_end_idx] = neighbor_frac_train
    gap_extension_epoch[:train_end_idx] = gap_extension_train


    t_value_epoch = t_value_static.copy()
    t_obs_epoch = t_obs_static.copy()
    pm25_nonan_train = np.nan_to_num(target[:train_end_idx], nan=0.0)
    t_value_epoch[:train_end_idx] = np.where(effective_observed_train, pm25_nonan_train, 0.0).astype(np.float32)
    t_obs_epoch[:train_end_idx] = effective_observed_train.astype(np.float32)

    return features_epoch, baseline_epoch, neighbor_frac_epoch, gap_extension_epoch, t_value_epoch, t_obs_epoch, long_durations


def evaluate_named_scenario_masks(
    model, features, aux_raw, target, real_observed, named_masks, region_start_idx, seq_len, batch_size,
    mask_start_idx, weight_base, station_fallback, alpha_cfg, device,
):
    if not named_masks:
        return None
    model.eval()
    maes = []
    for name, scenario_mask in named_masks.items():
        features_masked = features.copy()
        n_t = scenario_mask.shape[0]
        abs_slice = slice(region_start_idx, region_start_idx + n_t)
        features_masked[abs_slice, :, 0][scenario_mask] = 0.0
        features_masked[abs_slice, :, mask_start_idx][scenario_mask] = 0.0

        baseline_window = build_scenario_baseline(target, real_observed, scenario_mask, region_start_idx, weight_base, station_fallback)
        baseline_full = np.zeros_like(target)
        baseline_full[abs_slice] = baseline_window

        observed_masked = real_observed.copy()
        observed_masked[abs_slice][scenario_mask] = False
        neighbor_frac_full = np.zeros_like(target)
        neighbor_frac_full[abs_slice] = compute_neighbor_frac(observed_masked[abs_slice])

        gap_extension_full = build_scenario_gap_extension(real_observed, scenario_mask, region_start_idx, seq_len)
        t_value_full, t_obs_full = build_scenario_t_value_arrays(target, real_observed, scenario_mask, region_start_idx)

        indices = list(range(max(seq_len, region_start_idx), region_start_idx + n_t))
        ds = GraphWindowDataset(features_masked, aux_raw, target, baseline_full, neighbor_frac_full, gap_extension_full, t_value_full, t_obs_full, real_observed.astype(np.float32), indices, seq_len)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

        preds, trues = [], []
        with torch.no_grad():
            for x, aux, y, b, nf, ge, tv, tm, _m in loader:
                residual_pred, gap_log = model(x.to(device), aux.to(device), ge.to(device), tv.to(device), tm.to(device))
                alpha_gate = compute_alpha(
                    gap_log, nf.to(device),
                    alpha_cfg["gap_log_alpha_threshold"], alpha_cfg["gap_log_alpha_scale"],
                    alpha_cfg["neighbor_alpha_threshold"], alpha_cfg["neighbor_alpha_scale"],
                )
                final_pred = b.to(device) + (1.0 - alpha_gate) * residual_pred
                preds.append(final_pred.cpu().numpy())
                trues.append(y.numpy())
        y_pred = np.concatenate(preds, axis=0)
        y_true = np.concatenate(trues, axis=0)
        real_obs_region = real_observed[abs_slice]
        eval_mask = scenario_mask & real_obs_region
        if eval_mask.sum() == 0:
            continue
        maes.append(float(np.mean(np.abs(y_pred[eval_mask] - y_true[eval_mask]))))
    model.train()
    return float(np.mean(maes)) if maes else None


def load_val_scenario_masks(mask_file: Path, selection_types: set[str]) -> dict[str, np.ndarray]:
    out = {}
    with np.load(mask_file, allow_pickle=True) as masks:
        for key in masks.files:
            if key == "observed":
                continue
            if key.split("_", 1)[0] in selection_types:
                out[key] = masks[key].astype(bool)
    return out


def run_epoch_train(model, loader, device, alpha_cfg, optimizer):
    model.train()
    losses = []
    final_preds_all, targets_all, masks_all = [], [], []
    for x, aux, y, baseline, neighbor_frac, gap_extension, t_value, t_obs, m in loader:
        x, aux, y = x.to(device), aux.to(device), y.to(device)
        baseline, neighbor_frac, gap_extension = baseline.to(device), neighbor_frac.to(device), gap_extension.to(device)
        t_value, t_obs, m = t_value.to(device), t_obs.to(device), m.to(device)
        residual_pred, gap_log = model(x, aux, gap_extension, t_value, t_obs)
        alpha_gate = compute_alpha(
            gap_log, neighbor_frac,
            alpha_cfg["gap_log_alpha_threshold"], alpha_cfg["gap_log_alpha_scale"],
            alpha_cfg["neighbor_alpha_threshold"], alpha_cfg["neighbor_alpha_scale"],
        )
        residual_target = y - baseline
        valid = m > 0.5
        loss = torch.abs(residual_pred[valid] - residual_target[valid]).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        final_pred = baseline + (1.0 - alpha_gate) * residual_pred
        losses.append(loss.item())
        final_preds_all.append(final_pred.detach().cpu().numpy())
        targets_all.append(y.detach().cpu().numpy())
        masks_all.append(m.detach().cpu().numpy())
    metrics = masked_metrics(np.concatenate(final_preds_all), np.concatenate(targets_all), np.concatenate(masks_all))
    return float(np.mean(losses)), metrics


def run_epoch_eval(model, loader, device, alpha_cfg):
    model.eval()
    losses = []
    final_preds_all, targets_all, masks_all = [], [], []
    with torch.no_grad():
        for x, aux, y, baseline, neighbor_frac, gap_extension, t_value, t_obs, m in loader:
            x, aux, y = x.to(device), aux.to(device), y.to(device)
            baseline, neighbor_frac, gap_extension = baseline.to(device), neighbor_frac.to(device), gap_extension.to(device)
            t_value, t_obs, m = t_value.to(device), t_obs.to(device), m.to(device)
            residual_pred, gap_log = model(x, aux, gap_extension, t_value, t_obs)
            alpha_gate = compute_alpha(
                gap_log, neighbor_frac,
                alpha_cfg["gap_log_alpha_threshold"], alpha_cfg["gap_log_alpha_scale"],
                alpha_cfg["neighbor_alpha_threshold"], alpha_cfg["neighbor_alpha_scale"],
            )
            residual_target = y - baseline
            valid = m > 0.5
            loss = torch.abs(residual_pred[valid] - residual_target[valid]).mean()
            final_pred = baseline + (1.0 - alpha_gate) * residual_pred
            losses.append(loss.item())
            final_preds_all.append(final_pred.cpu().numpy())
            targets_all.append(y.cpu().numpy())
            masks_all.append(m.cpu().numpy())
    metrics = masked_metrics(np.concatenate(final_preds_all), np.concatenate(targets_all), np.concatenate(masks_all))
    return float(np.mean(losses)), metrics


def train(config_path: Path, dataset: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    DATA_PATH = dataset
    RUN_OUTPUT_DIR = output
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", DEFAULT_SEED))
    set_seed(seed)

    alpha_cfg = {
        "gap_log_alpha_threshold": cfg.get("gap_log_alpha_threshold", 1.9459),
        "gap_log_alpha_scale": cfg.get("gap_log_alpha_scale", 1.0),
        "neighbor_alpha_threshold": cfg.get("neighbor_alpha_threshold", 0.5),
        "neighbor_alpha_scale": cfg.get("neighbor_alpha_scale", 0.15),
    }
    aug_cfg = cfg.get("synthetic_augmentation", {})

    df_raw = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df_raw["Time"] = pd.to_datetime(df_raw["Time"])
    train_end = pd.Timestamp(cfg["split"]["train_end"])
    stats = compute_stats(df_raw, train_end)
    df_norm = apply_stats(df_raw, stats)

    features, aux_raw, target, mask, codes, times = build_arrays(df_raw, df_norm)
    real_observed = mask.astype(bool)
    num_nodes = len(codes)
    seq_len = cfg["seq_len"]

    baseline_static, no_neighbor_flag, neighbor_frac_static = build_idw_baseline_array(df_raw, codes, times, train_end)
    gap_extension_static = build_real_gap_extension_array(real_observed, seq_len)
    t_value_static, t_obs_static = build_real_t_value_arrays(target, real_observed)

    times_arr = np.array(times, dtype="datetime64[ns]")
    t_value_train_real = t_value_static[times_arr <= train_end.to_datetime64()]
    t_obs_train_real = t_obs_static[times_arr <= train_end.to_datetime64()]
    t_value_mean = float(t_value_train_real[t_obs_train_real > 0].mean())
    t_value_std = float(t_value_train_real[t_obs_train_real > 0].std())

    coords = df_raw[["Code", "Lat", "Lon"]].drop_duplicates("Code").set_index("Code").loc[codes].to_numpy(dtype=np.float32)
    adjacency, bearing, distance_km = build_graph_geometry(coords, k=cfg["graph_k"], sigma=cfg["graph_sigma_km"])
    reliability = build_reliability(df_raw, train_end).set_index("Code").loc[codes][RELIABILITY_COLS].to_numpy(dtype=np.float32)

    lat = coords[:, 0][:, None].astype(np.float64)
    lon = coords[:, 1][:, None].astype(np.float64)
    dist = haversine_km(lat, lon, lat.T, lon.T)
    np.fill_diagonal(dist, np.inf)
    weight_base = 1.0 / np.power(dist, 2)
    train_mask_time = times_arr <= train_end.to_datetime64()
    station_fallback = np.nanmedian(np.where(real_observed[train_mask_time], target[train_mask_time], np.nan), axis=0)
    global_fallback = float(np.nanmedian(station_fallback))
    station_fallback = np.where(np.isnan(station_fallback), global_fallback, station_fallback).astype(np.float32)

    train_idx, val_idx, test_idx = split_indices(times, seq_len, cfg["split"]["train_end"], cfg["split"]["val_end"])
    train_end_idx = train_idx[-1] + 1

    val_ds = GraphWindowDataset(features, aux_raw, target, baseline_static, neighbor_frac_static, gap_extension_static, t_value_static, t_obs_static, mask, val_idx, seq_len)
    test_ds = GraphWindowDataset(features, aux_raw, target, baseline_static, neighbor_frac_static, gap_extension_static, t_value_static, t_obs_static, mask, test_idx, seq_len)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    scenario_cfg = cfg.get("scenario_selection", {})
    use_scenario_selection = bool(scenario_cfg.get("enabled", False))
    val_scenario_masks: dict[str, np.ndarray] = {}
    region_start_idx = None
    if use_scenario_selection:
        val_mask_file = Path(scenario_cfg.get("val_mask_file", "data/masks/val_masks_pm25.npz"))
        selection_types = set(scenario_cfg.get("selection_types", ["block", "outage"]))
        val_scenario_masks.update(load_val_scenario_masks(val_mask_file, selection_types))
        any_existing = next(iter(val_scenario_masks.values())) if val_scenario_masks else None
        val_window_len = any_existing.shape[0] if any_existing is not None else (val_idx[-1] - val_idx[0] + 1)
        val_window_start_time = np.datetime64(scenario_cfg.get("val_start", "2024-09-01 00:00:00"))
        region_start_idx = next(i for i, t in enumerate(times) if t >= val_window_start_time)

        val_scenario_masks["synthetic_long_wholestation"] = generate_fixed_validation_mask(
            t_total=val_window_len, num_nodes=num_nodes, seed=scenario_cfg.get("synthetic_val_seed", 999001),
            n_short_single_events=0, n_short_multi_events=0,
            n_long_single_events=aug_cfg.get("val_n_long_single_events", 40),
            long_duration_range_h=tuple(aug_cfg.get("long_duration_range_h", [1.0, 750.0])),
            n_whole_station_events=aug_cfg.get("val_n_whole_station_events", 6),
            whole_station_coverage=aug_cfg.get("whole_station_coverage", 0.97),
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ReGAP(
        input_dim=features.shape[-1], hidden_dim=cfg["hidden_dim"], num_layers=cfg["num_layers"], dropout=cfg["dropout"],
        adjacency=torch.from_numpy(adjacency).to(device), reliability=torch.from_numpy(reliability).to(device),
        bearing=torch.from_numpy(bearing).to(device), distance_km=torch.from_numpy(distance_km).to(device),
        mask_start_idx=len(CONTINUOUS_COLS), mask_dim=len(MASK_COLS),
        propagation_mode=cfg["propagation_mode"], alpha=cfg["wind_alpha"],
        initial_missing_mix=cfg.get("initial_missing_mix", 0.5), fixed_missing_mix=cfg.get("fixed_missing_mix"),
        gap_bucket_boundaries=GAP_BUCKET_BOUNDARIES, t_value_mean=t_value_mean, t_value_std=t_value_std,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    best_val = float("inf")
    best_epoch = -1
    best_state = None
    fallback_val = float("inf")
    fallback_epoch = -1
    fallback_state = None
    best_plain_val = float("inf")
    found_scenario_candidate = False
    selection_min_epoch = int(scenario_cfg.get("min_epoch", 1))
    selection_val_tolerance = float(scenario_cfg.get("val_tolerance", 1.0))

    history = []
    all_long_durations: list[float] = []
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_rng = np.random.default_rng(seed * 1000 + epoch)
        features_epoch, baseline_epoch, neighbor_frac_epoch, gap_extension_epoch, t_value_epoch, t_obs_epoch, long_durations = build_epoch_train_arrays(
            features, target, real_observed, baseline_static, neighbor_frac_static, gap_extension_static,
            t_value_static, t_obs_static, train_end_idx, seq_len, num_nodes, len(CONTINUOUS_COLS),
            weight_base, station_fallback, aug_cfg, epoch_rng,
        )
        all_long_durations.extend(long_durations)

        train_ds = GraphWindowDataset(features_epoch, aux_raw, target, baseline_epoch, neighbor_frac_epoch, gap_extension_epoch, t_value_epoch, t_obs_epoch, mask, train_idx, seq_len)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)

        train_loss, train_metrics = run_epoch_train(model, train_loader, device, alpha_cfg, optimizer)
        val_loss, val_metrics = run_epoch_eval(model, val_loader, device, alpha_cfg)

        scenario_val_mae = None
        if use_scenario_selection:
            scenario_val_mae = evaluate_named_scenario_masks(
                model, features, aux_raw, target, real_observed, val_scenario_masks, region_start_idx,
                seq_len, cfg["batch_size"], len(CONTINUOUS_COLS), weight_base, station_fallback, alpha_cfg, device,
            )

        row = {
            "epoch": epoch, "train_loss": train_loss, "train_mae": train_metrics["mae"],
            "val_loss": val_loss, "val_mae": val_metrics["mae"], "val_rmse": val_metrics["rmse"], "val_r2": val_metrics["r2"],
            "scenario_val_mae": scenario_val_mae,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))

        best_plain_val = min(best_plain_val, val_metrics["mae"])
        if val_metrics["mae"] < fallback_val:
            fallback_val = val_metrics["mae"]
            fallback_epoch = epoch
            fallback_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        if use_scenario_selection and scenario_val_mae is not None:
            eligible = epoch >= selection_min_epoch and val_metrics["mae"] <= best_plain_val * (1.0 + selection_val_tolerance)
            if eligible and scenario_val_mae < best_val:
                best_val = scenario_val_mae
                best_epoch = epoch
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                found_scenario_candidate = True
        elif not use_scenario_selection and val_metrics["mae"] < best_val:
            best_val = val_metrics["mae"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if use_scenario_selection and not found_scenario_candidate:
        best_val, best_epoch, best_state = fallback_val, fallback_epoch, fallback_state

    model.load_state_dict(best_state)
    test_loss, test_metrics = run_epoch_eval(model, test_loader, device, alpha_cfg)

    run_id = cfg["run_id"]
    run_dir = RUN_OUTPUT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, run_dir / "best_model.pt")
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False, encoding="utf-8-sig")

    durations_arr = np.array(all_long_durations) if all_long_durations else np.array([0.0])
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "best_epoch": best_epoch, "best_val_mae": best_val, "test_loss": test_loss, "test_metrics": test_metrics,
                "selection_metric": "scenario_val_mae" if use_scenario_selection else "val_mae",
                "no_neighbor_fallback_frac_overall": float(no_neighbor_flag.mean()),
                "alpha_cfg": alpha_cfg, "gap_bucket_boundaries": GAP_BUCKET_BOUNDARIES,
                "t_value_mean": t_value_mean, "t_value_std": t_value_std,
                "graph_k": cfg["graph_k"], "graph_sigma_km": cfg["graph_sigma_km"], "propagation_mode": cfg["propagation_mode"],
                "sampled_long_duration_stats_all_epochs": {
                    "n": int(len(durations_arr)), "p50": float(np.percentile(durations_arr, 50)),
                    "p95": float(np.percentile(durations_arr, 95)), "p99": float(np.percentile(durations_arr, 99)),
                    "max": float(durations_arr.max()),
                },
                "device": str(device),
            },
            f, ensure_ascii=False, indent=2,
        )

    print(json.dumps({"run_id": run_id, "best_epoch": best_epoch, "best_val_mae": best_val, "test_metrics": test_metrics}, indent=2))
