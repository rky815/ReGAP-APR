"""Evaluate the five frozen ReGAP models on 14 APR masks and five gap interiors."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from apr_eval.engine import check_inputs, load_models, load_panel, predict, prepare
from apr_eval.protocol import SEEDS, WINDOW, aggregate, load_scenarios, score

ROOT = Path(__file__).resolve().parent


def smoke_test(panel, cases, models, cfg, device, batch_size):
    """Exercise the year boundary and confirm that changing hidden labels has no effect."""
    hours = [0, 1, 23, 24, 48, 84, 308, 730, 1439, 1440, 1452, 1462, 1463]
    for case in cases:
        if case.name not in ("point_5", "block_72h", "leave_station_out_5stations"):
            continue
        inputs = prepare(panel, case.hidden)
        changed = replace(panel, features=panel.features.copy(), truth=panel.truth.copy())
        changed.truth[case.hidden] = 123456.0
        changed.features[WINDOW:-1, :, 0][case.hidden] = -123456.0
        masked = prepare(changed, case.hidden)
        for key, value in vars(inputs).items():
            if not np.array_equal(value, getattr(masked, key)):
                raise ValueError(f"{case.name}: held-out values affect {key}.")
        estimates = predict(inputs, models, cfg, device, batch_size, hours)
        if estimates.shape != (len(SEEDS), len(hours), len(panel.codes)):
            raise ValueError("Unexpected model output dimensions.")
        print(f"{case.name}: masking check passed and {len(hours)} test hours evaluated.")


def write_table(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args):
    torch.set_num_threads(3)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Select --device cpu.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    if not (args.check_only or args.smoke_test) and args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Result directory is nonempty. Select a different --output directory.")
    assets = check_inputs(args.data, args.configs, args.checkpoints)
    cfg = assets[0][0]
    panel = load_panel(args.data, cfg)
    cases = load_scenarios(args.masks, panel.observed, panel.codes, panel.times)
    models = load_models(assets, panel, device)
    print(f"Verified {len(models)} models, {len(cases)} paired masks and "
          f"{sum(case.interior is not None for case in cases)} interiors. Device: {device}.", flush=True)
    if args.check_only:
        return
    if args.smoke_test:
        smoke_test(panel, cases, models, cfg, device, args.batch_size)
        return

    args.output.mkdir(parents=True, exist_ok=True)
    if args.save_predictions:
        (args.output / "predictions").mkdir()
    rows = []
    for case in cases:
        inputs = prepare(panel, case.hidden)
        predictions = predict(inputs, models, cfg, device, args.batch_size)[:, case.scored]
        rows.extend(score(case, predictions, panel.truth))
        if args.save_predictions:
            interior = (case.interior[case.scored] if case.interior is not None
                        else np.zeros(predictions.shape[1], dtype=bool))
            np.savez_compressed(
                args.output / "predictions" / f"{case.name}.npz",
                seeds=np.asarray(SEEDS), index=np.flatnonzero(case.scored),
                prediction=predictions, interior=interior,
            )
        print(f"{case.name}: {predictions.shape[1]} scored station-hours per seed.", flush=True)

    scenarios, summary = aggregate(rows)
    write_table(args.output / "per_seed.csv", rows)
    write_table(args.output / "scenarios.csv", scenarios)
    write_table(args.output / "summary.csv", summary)
    for row in summary:
        print(f"{row['group']}: MAE {row['mae']:.4f}, RMSE {row['rmse']:.4f}")
    print(f"Wrote CSV tables to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/observations.csv",
                        help="Uncompressed study CSV")
    parser.add_argument("--masks", type=Path, default=ROOT / "data/masks",
                        help="Directory containing the APR test NPZ and JSON")
    parser.add_argument("--configs", type=Path, default=ROOT / "configs")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints",
                        help="Directory containing five seed subdirectories")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=ROOT / "results/apr",
                        help="New or empty result directory (default: results/apr)")
    parser.add_argument("--save-predictions", action="store_true",
                        help="Save paired estimates by scenario in addition to the CSV tables")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-only", action="store_true",
                        help="Validate input files, load models and verify all paired masks")
    checks.add_argument("--smoke-test", action="store_true",
                        help="Check masking and run a few hours without writing results")
    args = parser.parse_args()
    if args.save_predictions and (args.check_only or args.smoke_test):
        parser.error("--save-predictions requires a full evaluation.")
    try:
        evaluate(args)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
