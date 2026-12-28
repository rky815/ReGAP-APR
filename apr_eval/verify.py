"""Compare local ReGAP evaluation tables against the archived study summaries."""

import argparse
import csv
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(output, tolerance=1e-4):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected a finite nonnegative absolute tolerance.")
    frozen = ROOT / "frozen"
    main = {r["key"]: r for r in read(frozen / "main14.csv") if r["method"] == "ReGAP"}
    core = {r["key"]: r for r in read(frozen / "interior.csv")}
    seeds = {r["key"]: r for r in read(frozen / "main14_neural_seed_stats.csv")
             if r["method"] == "ReGAP"}
    if len(main) != 14 or len(core) != 5 or set(seeds) != set(main):
        raise ValueError("Missing or incomplete frozen tables.")
    diffs = {}

    def compare(label, actual, expected):
        difference = abs(float(actual) - float(expected))
        if not math.isfinite(difference) or difference > tolerance:
            raise ValueError(f"{label}: obtained {actual}, expected {expected}.")
        diffs[label] = difference

    tables = read(output / "scenarios.csv")
    by_seed = read(output / "per_seed.csv")
    lookup = {(r["subset"], r["scenario"]): r for r in tables}
    per_seed = {(r["subset"], r["scenario"], r["seed"]): r for r in by_seed}
    if len(lookup) != 19 or len(tables) != 19 or len(per_seed) != 95 or len(by_seed) != 95:
        raise ValueError("Expected 19 scenario rows and 95 distinct seed rows.")

    for subset, reference in (("main", main), ("interior", core)):
        for name, ref in reference.items():
            local = lookup[subset, name]
            label = f"{name}/{subset}"
            if int(local["n"]) != int(ref["n"]):
                raise ValueError(f"{label}: wrong denominator.")
            for metric in ("mae", "rmse"):
                field = metric if subset == "main" else f"ReGAP_{metric}"
                compare(f"{label}/{metric}", local[metric], ref[field])
            if subset == "main":
                compare(f"{label}/mae_sd", local["mae_sd"], ref["mae_sd"])
            local_rows = []
            for seed in ("20260331", "20260401", "20260402", "20260403", "20260404"):
                row = per_seed[subset, name, seed]
                local_rows.append(row)
                if int(row["n"]) != int(ref["n"]):
                    raise ValueError(f"{label}/{seed}: wrong denominator.")
                if subset == "main":
                    compare(f"{label}/{seed}/mae", row["mae"], seeds[name][seed])
            for field in ("mae", "rmse"):
                scores = [float(r[field]) for r in local_rows]
                if not all(math.isfinite(v) and v >= 0 for v in scores):
                    raise ValueError(f"{label}: invalid {field} across seeds.")
                mean = statistics.fmean(scores)
                if not math.isclose(mean, float(local[field]), abs_tol=1e-12):
                    raise ValueError(f"{label}: seed mean disagrees with {field}.")
                if field == "mae" and not math.isclose(
                    statistics.stdev(scores), float(local["mae_sd"]), abs_tol=1e-12
                ):
                    raise ValueError(f"{label}: inconsistent sample standard deviation.")
    worst = max(diffs, key=diffs.get)
    print(f"Passed {len(diffs)} score comparisons and all paired counts. "
          f"Maximum absolute difference {diffs[worst]:.8g} ({worst}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=ROOT / "results/apr")
    parser.add_argument("--atol", type=float, default=1e-4)
    args = parser.parse_args()
    try:
        verify(args.output, args.atol)
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
