"""Check the published aggregates with the Python standard library. Does no inference."""
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
import csv
import json
import math

BASE = Path(__file__).resolve().parents[1] / "frozen"
SEEDS = ("20260331", "20260401", "20260402", "20260403", "20260404")
NETWORKS = ("ReGAP", "SPIN", "SAITS", "BRITS", "IGNNK")
RANDOM = ["point_" + pct for pct in ("5", "10", "20")]
CONT = (["block_%dh" % h for h in (6, 12, 24, 48, 72)] +
        ["outage_%dh" % h for h in (24, 72, 168)] +
        ["leave_station_out_%dstations" % n for n in (5, 10)])
CASES = RANDOM + CONT + ["local_event"]
LONG = [CONT[i] for i in (4, 6, 7, 8, 9)]
AVG = "equal_weight_mean"


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def equal(value, expected, tol=1e-10):
    require(math.isclose(float(value), float(expected), rel_tol=0, abs_tol=tol),
            f"Found {value}, expected {expected} (tolerance {tol}).")


def read(name, count, *identity):
    with (BASE / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [tuple(r[k] for k in identity) for r in rows]
    require(len(set(keys)) == len(rows) == count, f"{name}: missing or duplicate records")
    return rows


def avg(rows, field):
    return mean(float(r[field]) for r in rows)


def check_main():
    data = read("main14", 182, "key", "method")
    scores = {(r["key"], r["method"]): r for r in data}
    methods = set(r["method"] for r in data)
    require(len(methods) == 13, "Expected 13 methods")
    wins = {}
    for metric in ("mae", "rmse"):
        winners = []
        for key in CASES:
            group = [scores[key, m] for m in methods]
            require(len({r["n"] for r in group}) == 1, "Unpaired counts " + key)
            # The archive assigns consecutive ranks even to equal values.
            group.sort(key=lambda r: int(r["rank_" + metric]))
            require([int(r["rank_" + metric]) for r in group] == list(range(1, 14)), key)
            values = [float(r[metric]) for r in group]
            require(values == sorted(values) and values[0] > 0, "Ranks " + key)
            winners.append(group[0]["method"])
        require(winners == ["SPIN"]*3 + ["ReGAP"]*10 +
                ["linear24" if metric == "mae" else "ReGAP"], metric + " winners")
        wins[metric] = dict(Counter(winners))
    stats = read("main14_neural_seed_stats", 70, "key", "method")
    seeds = {(r["key"], r["method"]): r for r in stats}
    for key in CASES:
        for m in NETWORKS:
            row = seeds[key, m]
            values = [float(row[s]) for s in SEEDS]
            for value, field1, field2 in [(mean(values), "mae_mean", "mae"),
                                          (stdev(values), "mae_sd_sample", "mae_sd")]:
                equal(value, row[field1])
                equal(value, scores[key, m][field2])
    for key in CONT:
        for seed in SEEDS:
            first = min(methods, key=lambda m: float(seeds[key, m][seed]) if m in NETWORKS
                        else float(scores[key, m]["mae"]))
            require(first == "ReGAP", f"{key} seed {seed}")
    groups = {}
    for name, keys in [("all14", CASES), ("continuous10", CONT), ("random3", RANDOM)]:
        groups[name] = {met: round(avg([scores[k, "ReGAP"] for k in keys], met), 4)
                        for met in ("mae", "rmse")}
    return {"winners": wins, "ReGAP": groups, "continuous_seed_MAE_wins": 50}


def check_interior():
    rows = read("interior", 5, "key")
    variants = read("interior_variants", 74, "key", "position", "variant")
    denominators = dict(zip(LONG, (22817, 6868, 24781, 7036, 14060)))
    for r in rows:
        k = r["key"]
        equal(r["n"], denominators[k])
        for other in ("IDW", "SPIN"):
            delta = float(r[other + "_mae"]) - float(r["ReGAP_mae"])
            equal(delta, r[other + "_delta"])
            require(0 < float(r[other+"_lo"]) < delta < float(r[other+"_hi"]), k)
        for v in [a for a in variants if a["key"] == k]:
            if v["position"] == "one":
                equal(v["n"], int(r["eligible"]) - int(r["n"]))
            else:
                equal(v["n"], r["n"])
                for met in ("mae", "rmse"):
                    col = v["variant"] + "_" + met
                    if col in r:
                        equal(v[met], r[col])
    means = {m: avg(rows, m+"_mae") for m in ("ReGAP", "IDW", "SPIN", "Linear24", "partial", "six")}
    best = mean(min(float(r[m+"_mae"]) for m in ("IDW", "SPIN", "Linear24")) for r in rows)
    improvement = 100 * (1 - means["ReGAP"]/best)
    equal(round(improvement, 2), 7.96)
    retention = read("auxiliary_retention", 15, "key", "draw")
    equal(round(100*avg(retention, "retained"), 2), 58.65)
    strata = read("interior_spatial_heterogeneity", 18, "key", "stratum")
    for key in LONG:
        equal(sum(int(r["n"]) for r in strata if r["key"] == key), denominators[key])
    pct = []
    for level in ("Low", "Medium", "High"):
        part = [r for r in strata if r["stratum"] == level and r["key"] != AVG]
        a, = [r for r in strata if r["stratum"] == level and r["key"] == AVG]
        equal(sum(int(r["n"]) for r in part), a["n"])
        for field in ("ReGAP_mae", "IDW_mae", "SPIN_mae"):
            equal(avg(part, field), a[field])
        # The archived relative reduction compares the two equal-weight MAEs.
        for v in (part + [a]):
            for ref in ("SPIN", "IDW"):
                equal(1 - float(v["ReGAP_mae"])/float(v[ref+"_mae"]),
                      v["relative_reduction_vs_"+ref])
        pct.append(round(100*float(a["relative_reduction_vs_IDW"]), 2))
    require(pct == [3.39, 8.31, 10.30], "Stratum summary")
    return {"sum_across_scenarios": sum(denominators.values()),
            "MAE": {k: round(v, 4) for k, v in means.items()},
            "reduction_vs_best_per_scenario_pct": round(improvement, 2),
            "reduction_vs_IDW_by_stratum_pct": pct}


def check_additional():
    rows = read("continuous_hourly_threshold_metrics", 33, "key", "method")
    for method in ("ReGAP", "IDW", "SPIN"):
        part = [r for r in rows if r["method"] == method and r["key"] in CONT]
        a, = [r for r in rows if r["method"] == method and r["key"] == AVG]
        for col in ("n_all", "n_true_ge75"):
            equal(sum(int(r[col]) for r in part), a[col])
        for col in ("high_mae", "category6_accuracy", "hour_FPR", "hour_FNR"):
            equal(avg(part, col), a[col])
    months = read("monthly", 2, "month")
    require({v["month"] for v in months} == {"2024-11", "2024-12"}, "Test months")
    for v in months:
        for ref in ("SPIN", "IDW"):
            equal(v["continuous_scenarios"], 10)
            equal(v["ReGAP_wins_vs_"+ref], 10)
            require(float(v["ReGAP_mae"]) < float(v[ref+"_mae"]), "Monthly mean")
    blocks = read("block_sensitivity", 3, "block_days")
    require({int(v["block_days"]) for v in blocks} == {3, 7, 14}, "Block lengths")
    for v in blocks:
        equal(v["resamples"], 5000)
        equal(v["continuous_scenarios"], 10)
        for ref in ("SPIN", "IDW"):
            prefix = ref + "_minus_ReGAP_mae_"
            require(0 < float(v[prefix+"lo95"]) < float(v[prefix+"hi95"]), "Block CI")
    gap = read("gap_feature_forward", 6, "key")
    for r in gap:
        equal(100*(1-float(r["with_mae"])/float(r["without_mae"])), r["reduction_percent"])
    equal(round(avg(gap, "reduction_percent"), 2), 2.80)
    timing = read("inference_efficiency", 7, "method")
    for r in timing:
        require(float(r["q1_ms"]) <= float(r["total_ms"]) <= float(r["q3_ms"]), r["method"])
    read("alternative_locations", 80, "key", "subset", "method")
    read("multistation", 104, "key", "method")


if __name__ == "__main__":
    results = check_main()
    results["interior5"] = check_interior()
    check_additional()
    print(json.dumps(results, indent=2))
    print("PASS: archived table checks. No inference or interval re-estimation.")
