"""Check frozen alternative locations and multi-station masks without running a model."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SHAPE = (1464, 95)
GROUP_METHODS = ("ReGAP", "SPIN", "SAITS", "BRITS", "IGNNK", "idw", "kriging",
                 "linear24", "LOCF", "available", "LR", "neighbor_mean", "mean_fill")
ALT_METHODS = ("IDW", "Linear24", "ReGAP", "SPIN")
# References from the archived per-mask scoring digests and unrounded summaries.
# Each mask digest is computed on row-major uint8 values, one byte per station-hour.
MASK_REFERENCES = {
    "alternative_locations": "7f3481091f5b985c4cfae29a58fdd53d98cefd3314fa55e4af42c0ff159ebacb",
    "multistation": "421f3e780c6dc968d15a6d7a93477493fbf548dec44bfeaa8e1bd8f87544c31c",
}
TABLE_REFERENCES = {
    "alternative_locations": "b6eb1d162f87717fe82f9a6ebabda2f525c44be3aa5bd86634514240458e7908",
    "multistation": "f4f936b19bab097caca105213d8fc50cfbbd80ae9a678f2c74084d556586f152",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(mapping):
    content = json.dumps(mapping, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()


def digest(mask):
    return hashlib.sha256(mask.astype(np.uint8).tobytes(order="C")).hexdigest()


def load_panel(path, meta):
    """Check availability and compute great-circle distances in the frozen station order."""
    import pandas as pd

    cols = ["Time", "Code", "Lat", "Lon", "PM2p5", "PM2p5_observed_mask"]
    frame = pd.read_csv(path, usecols=cols, encoding="utf-8-sig", dtype={"Code": str})
    require(len(frame) == 8784 * 95, "Expected the full 2024 study panel")
    frame = frame.sort_values(["Time", "Code"])
    require(not frame.duplicated(["Time", "Code"]).any(), "Duplicate station-hours")
    require(np.all(frame.Code.to_numpy().reshape(-1, 95) == np.asarray(meta["codes"])),
            "Station codes differ from the mask metadata")
    test = frame.tail(1464 * 95)
    require(np.all(test.Time.to_numpy().reshape(SHAPE) == np.asarray(meta["times"])[:, None]),
            "Incorrect test-hour order")
    observed = test.PM2p5_observed_mask.to_numpy()
    require(np.array_equal(observed, np.isfinite(test.PM2p5.to_numpy())),
            "PM2.5 values and observation flags disagree")
    coords = frame[["Code", "Lat", "Lon"]].drop_duplicates()
    require(len(coords) == 95, "Expected one location per station")
    lat, lon = np.radians(coords[["Lat", "Lon"]].to_numpy(dtype=float).T)
    require(np.isfinite(lat).all() and np.isfinite(lon).all(), "Missing station coordinates")
    a = np.sin((lat - lat[:, None]) / 2)**2
    a += np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon - lon[:, None]) / 2)**2
    distance = 2 * 6371.0088 * np.arcsin(np.sqrt(a))
    np.fill_diagonal(distance, np.inf)
    return observed.reshape(SHAPE).astype(bool), distance


def check_alternatives(meta, observed):
    schedules = {}
    for hours in (6, 24):
        for total in (72, 144):
            for rep in (1, 2, 3):
                schedules[f"control_{hours}_{total}_{rep}"] = hours, total
    for hours in (72, 168):
        for rep in (1, 2):
            schedules[f"redraw_outage_{hours}_{rep}"] = hours, None

    counts, digests = {}, {}
    with np.load(DATA / "masks/test_masks_pm25.npz", allow_pickle=False) as original, \
            np.load(DATA / "extensions/alternative_masks.npz", allow_pickle=False) as archive:
        require(sorted(archive.files) == sorted(schedules), "Expected 12 controls and four redraws")
        for key, (hours, total) in schedules.items():
            mask = archive[key]
            require(mask.shape == SHAPE and mask.dtype == np.bool_, f"{key}: invalid mask")
            if observed is not None:
                require(observed[mask].all(), f"{key}: originally missing targets")
            # For each station, the difference of successive run boundaries is its gap length.
            padded = np.pad(mask.T.astype(np.int8), ((0, 0), (1, 1)))
            changes = np.diff(padded, axis=1)
            starts, ends = np.where(changes == 1)[1], np.where(changes == -1)[1]
            require(np.all(ends - starts == hours), f"{key}: incorrect contiguous gap length")
            if total is None:
                source = f"outage_{hours}h"
                prior = original[source]
                require(prior.shape == SHAPE and prior.dtype == np.bool_ and
                        digest(prior) == meta["scenarios"][source]["sha256_c_order_uint8"],
                        f"{source}: incorrect original mask")
                total = prior.sum(axis=0)
                # Only the same-duration original outage is excluded. Other redraws may overlap.
                counts[key, "new_only"] = int((mask & ~prior).sum())
            require(np.all(mask.sum(axis=0) == total), f"{key}: station exposure mismatch")
            counts[key, "full"] = int(mask.sum())
            digests[key] = digest(mask)
    require(fingerprint(digests) == MASK_REFERENCES["alternative_locations"],
            "Alternative locations differ from the archived scored station-hours")
    return counts


def check_multistation(observed, distance):
    records = json.loads((DATA / "extensions/multistation_events.json").read_text(encoding="utf-8"))
    expected = [(rep, i) for rep in (1, 2, 3) for i in range(1, 11)]
    require([(r["rep"], r["event"]) for r in records] == expected, "Expected three ordered batches of ten events")
    centers = set()
    for row in records:
        t, near, far = row["t"], row["near"], row["far"]
        start = 24 + 144 * (row["event"] - 1)
        require(type(t) is int and start <= t <= start + 48, "Incorrect start in six-day band")
        for stations in (near, far):
            require(len(stations) == len(set(stations)) == 5 and
                    all(type(x) is int and 0 <= x < 95 for x in stations), "Invalid station list")
        center = near[0]
        require(center == far[0] and center not in centers, "Unpaired or repeated center station")
        centers.add(center)
        if observed is not None:
            eligible = observed[t:t+72].all(axis=0)
            nearest = np.argsort(np.where(eligible, distance[center], np.inf))[:4]
            require(near[1:] == nearest.tolist() and distance[center, nearest].max() <= 30,
                    "Near group must contain the four closest eligible neighbors within 30 km")
            require(distance[np.ix_(far, far)].min() >= 60, "Dispersed stations must be at least 60 km apart")

    counts, digests = {}, {}
    for hours in (24, 72):
        for size in (3, 5):
            for geo in ("near", "far"):
                key = f"{geo}_{size}_{hours}"
                counts[key,] = 0
                for rep in (1, 2, 3):
                    mask = np.zeros(SHAPE, dtype=bool)
                    for row in records:
                        if row["rep"] != rep:
                            continue
                        # The shorter event is centered within the 72-hour event.
                        t = row["t"] + (72 - hours) // 2
                        require(24 <= t and t + hours <= SHAPE[0] - 24, f"{key}: incomplete context")
                        mask[t:t+hours, row[geo][:size]] = True
                    n = int(mask.sum())
                    require(n == 10 * hours * size and np.all(mask.sum(1)[mask.any(1)] == size),
                            f"{key}: incorrect event count or simultaneous station count")
                    if observed is not None:
                        require(observed[mask].all(), f"{key}: originally missing targets")
                    counts[key,] += n
                    digests[f"{key}_{rep}"] = digest(mask)
    require(fingerprint(digests) == MASK_REFERENCES["multistation"],
            "Multi-station masks differ from the archived scored station-hours")
    return counts


def check_table(name, counts, methods):
    multi = name == "multistation"
    expected = {(*group, method) for group in counts for method in methods}
    values = {}
    with (ROOT / "frozen" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            group = (row["key"],) if multi else (row["key"], row["subset"])
            item = (*group, row["method"])
            require(item in expected, f"{name}: duplicate or unexpected {item}")
            expected.remove(item)
            n, mae, rmse = int(row["n"]), float(row["mae"]), float(row["rmse"])
            require(n == counts[group] and n > 0, f"{item}: wrong denominator")
            require(0 <= mae <= rmse and math.isfinite(rmse), f"{item}: invalid errors")
            batch = []
            if multi:
                batch = [float(row[f"mae_batch_{i}"]) for i in (1, 2, 3)]
                require(all(x >= 0 for x in batch) and math.isclose(mae, sum(batch) / 3, abs_tol=1e-12,
                                                                  rel_tol=1e-12), f"{item}: inconsistent batch MAEs")
            values["/".join(item)] = [n, mae, rmse, *batch]
    require(not expected, f"{name}: missing rows {sorted(expected)}")
    require(fingerprint(values) == TABLE_REFERENCES[name], f"{name}: changed frozen metrics")
    return len(values)


def verify(path):
    meta = json.loads((DATA / "masks/test_masks_metadata.json").read_text(encoding="utf-8"))
    observed, distance = load_panel(path, meta) if path is not None else (None, None)
    alt = check_alternatives(meta, observed)
    groups = check_multistation(observed, distance)
    a = check_table("alternative_locations", alt, ALT_METHODS)
    g = check_table("multistation", groups, GROUP_METHODS)
    print(f"Alternative locations: 16 masks, 4 new_only subsets, {a} frozen rows verified.")
    print("new_only n: " + ", ".join(f"{key}={n}" for (key, subset), n in alt.items() if subset == "new_only"))
    print(f"Multi-station: 30 paired events, 24 masks, 8 settings, {g} frozen rows verified.")
    if observed is None:
        print("No panel supplied. Original availability and geographic distances were not checked.")
    else:
        print("Panel verified for test ordering, target availability and near/far station placement.")
    print("No predictions were generated or rescored.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Prepared observations CSV (auto-detect data/observations.csv)")
    args = parser.parse_args()
    default = DATA / "observations.csv"
    try:
        verify(args.data if args.data is not None else default if default.is_file() else None)
    except (OSError, ValueError, TypeError, KeyError, IndexError, BadZipFile) as exc:
        parser.error(str(exc))
