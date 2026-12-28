"""Station-hour pairing, temporal support and error aggregation."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


MANIFEST = read_json(Path(__file__).with_name("pairing.json"))
SEEDS = tuple(MANIFEST["seeds"])
SCENARIOS = tuple(MANIFEST["paired_hashes"])
INTERIORS = tuple(k for k, v in MANIFEST["paired_hashes"].items() if "core_n" in v)
CONTINUOUS = tuple(k for k in SCENARIOS if k.startswith(("block_", "outage_", "leave_")))
WINDOW = 24
TEST_HOURS = 1464
STATIONS = 95
TEST_START = 7320


def digest(mask):
    return hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def interior_mask(scored, visible):
    """Require both 24-hour sides inside the test span, with no visible local PM2.5."""
    windows = np.lib.stride_tricks.sliding_window_view(visible, 2 * WINDOW + 1, axis=0)
    interior = np.zeros_like(scored)
    # At the centre, scored implies invisible. Both sides exclude the centre.
    interior[WINDOW:-WINDOW] = scored[WINDOW:-WINDOW] & ~windows.any(axis=-1)
    return interior


@dataclass(frozen=True)
class Scenario:
    name: str
    hidden: np.ndarray
    scored: np.ndarray
    interior: np.ndarray | None


def load_scenarios(directory, observed, codes, times):
    """Reject mismatched station orders, timestamps and even count-preserving swaps."""
    meta = read_json(directory / "test_masks_metadata.json")
    if list(codes) != meta["codes"] or not np.array_equal(
        times, np.asarray(meta["times"], dtype="datetime64[ns]")
    ):
        raise ValueError("Station or hour ordering disagrees with the mask metadata.")
    if observed.shape != (TEST_HOURS, STATIONS) or observed.dtype != np.bool_:
        raise ValueError("Expected a boolean 1464 x 95 PM2.5 observation mask.")
    result = []
    with np.load(directory / "test_masks_pm25.npz", allow_pickle=False) as masks:
        for name, ref in MANIFEST["paired_hashes"].items():
            if meta["scenario_modes"][name] != "pm25_only":
                raise ValueError(f"{name}: expected APR PM2.5-only masking metadata.")
            hidden = masks[name]
            if hidden.shape != observed.shape or hidden.dtype != np.bool_:
                raise ValueError(f"{name}: incorrect mask dimensions or type.")
            details = meta["scenarios"][name]
            if (digest(hidden) != details["sha256_c_order_uint8"]
                    or hidden.sum() != details["hidden"]):
                raise ValueError(f"{name}: artificial holdout differs from its metadata.")
            scored = hidden & observed
            if scored.sum() != ref["station_hours"] or digest(scored) != ref["q_sha256"]:
                raise ValueError(f"{name}: scored station-hours disagree with the reference.")
            interior = None
            if name in INTERIORS:
                interior = interior_mask(scored, observed & ~hidden)
                if interior.sum() != ref["core_n"] or digest(interior) != ref["core_sha256"]:
                    raise ValueError(f"{name}: interior station-hours disagree with the reference.")
            result.append(Scenario(name, hidden, scored, interior))
    return result


def window_indices(hours, total):
    """Indices into [24 pre-test hours, test span, one padding row]."""
    hours = np.asarray(hours, dtype=np.int64)
    if hours.ndim != 1 or not hours.size or hours.min() < 0 or hours.max() >= total:
        raise ValueError("Hours must be a nonempty vector of test indices.")
    offsets = np.arange(WINDOW, 0, -1)
    past = hours[:, None] - offsets + WINDOW
    future = np.minimum(hours[:, None] + offsets, total) + WINDOW
    return past, future


def score(scenario, predictions, truth):
    """Predictions are in seed and row-major scored station-hour order."""
    if predictions.shape != (len(SEEDS), int(scenario.scored.sum())):
        raise ValueError("Prediction shape does not match the paired target set.")
    errors = predictions.astype(np.float64) - truth[scenario.scored].astype(np.float64)
    if not np.isfinite(errors).all():
        raise ValueError("Every held-out station-hour must have finite truth and prediction.")
    subsets = {"main": errors}
    if scenario.interior is not None:
        subsets["interior"] = errors[:, scenario.interior[scenario.scored]]
    for subset, err in subsets.items():
        for seed, values in zip(SEEDS, err):
            yield {
                "scenario": scenario.name, "subset": subset, "seed": seed,
                "n": values.size, "mae": float(np.abs(values).mean()),
                "rmse": float(np.sqrt(np.square(values).mean())),
            }


def aggregate(rows):
    """Average seed scores first. Each scenario then receives equal weight."""
    groups = {
        "all_14": ("main", SCENARIOS),
        "continuous_10": ("main", CONTINUOUS),
        "random_3": ("main", tuple(k for k in SCENARIOS if k.startswith("point_"))),
        "interior_5": ("interior", INTERIORS),
    }
    scenarios = []
    for subset, names in (("main", SCENARIOS), ("interior", INTERIORS)):
        for name in names:
            selected = [r for r in rows if r["scenario"] == name and r["subset"] == subset]
            if (sorted(r["seed"] for r in selected) != sorted(SEEDS)
                    or len({r["n"] for r in selected}) != 1):
                raise ValueError(f"{name}/{subset}: need all five seeds at the same denominator.")
            mae = np.array([r["mae"] for r in selected])
            scenarios.append({
                "scenario": name, "subset": subset, "n": selected[0]["n"],
                "mae": float(mae.mean()), "mae_sd": float(mae.std(ddof=1)),
                "rmse": float(np.mean([r["rmse"] for r in selected])),
            })
    summary = []
    for label, (subset, names) in groups.items():
        selected = [r for r in scenarios if r["scenario"] in names and r["subset"] == subset]
        summary.append({
            "group": label, "scenarios": len(selected),
            "mae": float(np.mean([r["mae"] for r in selected])),
            "rmse": float(np.mean([r["rmse"] for r in selected])),
        })
    return scenarios, summary
