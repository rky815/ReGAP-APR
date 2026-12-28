"""Verify the APR masks and prepare the bundled study panel offline."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import os
import shutil
import tempfile
import zlib
from zipfile import BadZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PANEL = ROOT / "data/observations.csv"
BUNDLED_ARCHIVE = ROOT / "data/observations.csv.gz"
ARCHIVE_SHA256 = "165b3a5947b7e4032c41dd314e023b56509155e3744afa640d6f830943a65a8b"
MASKS = ROOT / "data/masks"
PANEL_BYTES = 135_140_736
PANEL_SHA256 = "5c129ee133fdc22db58d56ebb190a57ea934287c532e039615352013df5a2043"
SEEDS = [20260331, 20260401, 20260402, 20260403, 20260404]
INTERIOR = {
    "block_72h": 22817,
    "outage_72h": 6868,
    "outage_168h": 24781,
    "leave_station_out_5stations": 7036,
    "leave_station_out_10stations": 14060,
}
TEST = [
    "point_5", "point_10", "point_20", "block_6h", "block_12h", "block_24h",
    "block_48h", "block_72h", "outage_24h", "outage_72h", "outage_168h",
    "leave_station_out_5stations", "leave_station_out_10stations", "local_event",
]
VAL = TEST[:7] + ["outage_24h", "outage_72h"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_masks(split, names, first_hour):
    meta = json.loads((MASKS / f"{split}_masks_metadata.json").read_text(encoding="utf-8"))
    times = pd.date_range(first_hour, periods=1464, freq="h").strftime("%Y-%m-%d %H:%M:%S").tolist()
    codes = meta["codes"]
    require(meta["times"] == times and meta[f"{split}_start"] == times[0]
            and meta[f"{split}_end"] == times[-1], f"{split}: unexpected time axis")
    require(len(codes) == 95 and codes == sorted(set(codes)), f"{split}: check station codes")
    require(list(meta["scenarios"]) == names and meta["scenario_modes"] == dict.fromkeys(names, "pm25_only"),
            f"{split}: unexpected scenarios or masking modes")
    with np.load(MASKS / f"{split}_masks_pm25.npz", allow_pickle=False) as archive:
        require(archive.files == names, f"{split}: unexpected mask names or order")
        masks = {}
        for name in names:
            arr = archive[name]
            row = meta["scenarios"][name]
            require(arr.dtype == np.bool_ and arr.shape == (1464, 95), f"{split}/{name}: invalid array")
            digest = hashlib.sha256(arr.astype(np.uint8).tobytes(order="C")).hexdigest()
            require(digest == row["sha256_c_order_uint8"] and int(arr.sum()) == row["hidden"],
                    f"{split}/{name}: mask checksum or count mismatch")
            masks[name] = arr
    return meta, masks


def check_configs():
    for seed in SEEDS:
        cfg = json.loads((ROOT / f"configs/seed{seed}.json").read_text(encoding="utf-8"))
        selection = cfg["scenario_selection"]
        require(cfg["seed"] == seed and cfg["seq_len"] == 24
                and cfg["split"]["train_end"] == "2024-08-31 23:00:00"
                and cfg["split"]["val_end"] == "2024-10-31 23:00:00"
                and selection["val_start"] == "2024-09-01 00:00:00"
                and selection["val_mask_file"] == "data/masks/val_masks_pm25.npz"
                and set(selection["selection_types"]) == {"block", "outage"}
                and selection["synthetic_val_seed"] == 999001,
                f"Unexpected panel/mask settings for seed {seed}")


def check_bytes(src, dest=None):
    """Check decompressed bytes, optionally copying them to a private temporary file."""
    digest = hashlib.sha256()
    total = 0
    while block := src.read(1024 * 1024):
        total += len(block)
        require(total <= PANEL_BYTES, "Input exceeds the frozen panel size")
        digest.update(block)
        if dest is not None:
            dest.write(block)
    require(total == PANEL_BYTES and digest.hexdigest() == PANEL_SHA256,
            "Panel differs from the frozen study CSV. Check the file version and encoding.")


def check_panel(path, splits, compressed=False):
    pairing = json.loads((ROOT / "apr_eval/pairing.json").read_text(encoding="utf-8"))
    require(pairing["dataset_sha256"] == PANEL_SHA256 and pairing["seeds"] == SEEDS
            and list(pairing["paired_hashes"]) == TEST, "Inconsistent evaluation manifest")
    columns = ["Code", "Time", "Split", "PM2p5", "PM2p5_observed_mask"]
    frame = pd.read_csv(path, encoding="utf-8-sig", compression="gzip" if compressed else None,
                        usecols=columns, dtype={"Code": str})
    codes = splits["test"][0]["codes"]
    times = pd.date_range("2024-01-01", periods=8784, freq="h").strftime("%Y-%m-%d %H:%M:%S")
    require(len(frame) == 834480, "Unexpected station-hour count")
    for col, expected in [("Code", np.repeat(codes, 8784)), ("Time", np.tile(times, 95)),
                          ("Split", np.tile(np.repeat(["train", "val", "test"], [5856, 1464, 1464]), 95))]:
        require(np.array_equal(frame[col].to_numpy(), expected), f"Unexpected {col} axis or order")
    observed = frame["PM2p5_observed_mask"].to_numpy()
    require(np.array_equal(observed, np.isfinite(frame["PM2p5"].to_numpy())) and observed.sum() == 820323,
            "Unexpected PM2.5 availability")
    observed = observed.astype(bool).reshape(95, 8784).T
    for split, start in [("val", 5856), ("test", 7320)]:
        meta, masks = splits[split]
        obs = observed[start:start + 1464]
        for name, mask in masks.items():
            row = meta["scenarios"][name]
            scored = obs & mask
            require(int(scored.sum()) == row["scored"], f"{split}/{name}: scoring count mismatch")
            if split == "test":
                ref = pairing["paired_hashes"][name]
                score_hash = hashlib.sha256(scored.astype(np.uint8).tobytes(order="C")).hexdigest()
                require(score_hash == ref["q_sha256"] and int(scored.sum()) == ref["station_hours"],
                        f"{name}: scored positions disagree with the evaluation manifest")
            if split == "test" and name in INTERIOR:
                # The target itself is hidden. Require 24 complete hours on each side.
                visible = obs & ~mask
                windows = np.lib.stride_tricks.sliding_window_view(visible, 49, axis=0)
                interior = np.zeros_like(scored)
                interior[24:-24] = scored[24:-24] & ~windows.any(axis=-1)
                core_hash = hashlib.sha256(interior.astype(np.uint8).tobytes(order="C")).hexdigest()
                require(core_hash == ref["core_sha256"]
                        and int(interior.sum()) == row["interior"] == INTERIOR[name] == ref["core_n"],
                        f"{name}: interior count mismatch")
            if split == "test":
                suffix = f", interior={row['interior']}" if name in INTERIOR else ""
                print(f"{name}: hidden={row['hidden']}, scored={int(scored.sum())}{suffix}")
    print(f"Verified {len(frame):,} rows, {observed.sum():,} original targets and "
          f"{sum(INTERIOR.values()):,} interior scores across five scenarios.")


def run(args):
    splits = {"val": check_masks("val", VAL, "2024-09-01"),
              "test": check_masks("test", TEST, "2024-11-01")}
    require(splits["test"][0]["codes"] == splits["val"][0]["codes"], "Station orders differ")
    check_configs()
    print("Verified 14 test masks, 9 validation masks and the input settings for all five seeds.")
    if args.masks_only:
        return
    output = args.output
    if args.archive and args.archive.resolve() == BUNDLED_ARCHIVE.resolve():
        with args.archive.open("rb") as archive:
            require(hashlib.file_digest(archive, "sha256").hexdigest() == ARCHIVE_SHA256,
                    "The bundled archive differs from the original ReGAP compressed panel.")
        print("Verified the bundled data/observations.csv.gz against the upstream archive digest.")
    if args.check_only and args.archive:
        with gzip.open(args.archive, "rb") as src:
            check_bytes(src)
        check_panel(args.archive, splits, compressed=True)
        return
    if output.exists():
        # Never replace an existing file, even if a different archive was supplied.
        with output.open("rb") as src:
            check_bytes(src)
        if args.archive:
            with gzip.open(args.archive, "rb") as src:
                check_bytes(src)
        check_panel(output, splits)
        print(f"Verified existing panel at {output}")
        return
    require(args.archive is not None, "No extracted CSV found. Use --archive data/observations.csv.gz to prepare it, or add --check-only to verify the archive in memory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp) / "panel.csv"
        with gzip.open(args.archive, "rb") as src, pending.open("wb") as dest:
            check_bytes(src, dest)
        check_panel(pending, splits)
        # Publish a verified file without overwriting an existing path.
        try:
            os.link(pending, output)
        except FileExistsError:
            raise
        except OSError:
            # Some removable filesystems lack hard links. Use exclusive creation there.
            with pending.open("rb") as src, output.open("xb") as dst:
                try:
                    shutil.copyfileobj(src, dst)
                    dst.flush()
                except BaseException:
                    dst.close()
                    output.unlink()
                    raise
    print(f"Prepared {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Run python scripts/prepare_inputs.py --archive data/observations.csv.gz "
               "from the repository root. The software license does not cover the data. See docs/DATA.md.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--archive", type=Path, help="Gzip panel (bundled file: data/observations.csv.gz)")
    mode.add_argument("--masks-only", action="store_true", help="Check masks and configs without the panel")
    parser.add_argument("--output", type=Path, default=DEFAULT_PANEL,
                        help="Destination or existing CSV to verify (default: data/observations.csv)")
    parser.add_argument("--check-only", action="store_true",
                        help="Verify --archive or an existing CSV without writing files")
    try:
        run(parser.parse_args())
    except (OSError, EOFError, BadZipFile, ValueError, KeyError, TypeError, zlib.error) as exc:
        parser.error(str(exc))
