"""Check the released aggregate sensitivity tables with Python 3.10+."""

import csv
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b):
    if not isclose(float(a), float(b), rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"Values disagree: {a} vs {b}")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def main():
    comparison = read("u5_comparison")
    unique = read("u5_unique")
    summary = read("u5_summary")
    check((len(comparison), len(unique), len(summary)) == (32, 28, 6), "Index row counts")
    key = lambda r: (r["dataset"], r["run_id"])
    check(len(set(map(key, unique))) == 28, "Duplicate configurations")
    check(set(map(key, unique)) == set(map(key, comparison)), "Configuration coverage")
    for split, name in [("valid", "u5_points"), ("test", "u5_test_points")]:
        raw = {(key(r), r["axis"]): r for r in read(name)}
        check(len(raw) == 32, split)
        for row in comparison:
            source = raw[key(row), row["axis"]]
            for col in ["NDCG@10", "union_recall", "HR@10", "HR@5", "NDCG@5"]:
                close(row[col + "_" + split], source[col])

    for domain in ("Games", "Arts"):
        rows = [r for r in comparison if r["dataset"] == domain]
        defaults = [r for r in rows if r["run_id"] == "default"]
        check(len(defaults) == 3, domain)
        for axis, grid in [("rho", [0, .1, .2, .3, .4, .5]),
                           ("epsilon", [.01, .025, .05, .1, .2]),
                           ("commit", [.05, .1, .25, .5, 1])]:
            points = [r for r in rows if r["axis"] == axis]
            check(sorted(float(r["param_value"]) for r in points) == grid, axis)
            ref, = [r for r in summary if r["dataset"] == domain and r["axis"] == axis]
            for split in ("valid", "test"):
                metric = "NDCG@10_" + split
                scores = [float(r[metric]) for r in points]
                close(100 * (max(scores) - min(scores)), ref[split + "_span_pp"])
                for r in defaults:
                    close(r[metric], ref[split + "_default"])
        baseline = float(defaults[0]["NDCG@10_valid"])
        for file, col, grid, default in [
            ("beam", "beams", [5, 10, 20, 40], 20),
            ("correction", "beta", [0, .5, 1, 1.5, 2], 1),
            ("dimension", "proto_dim", [64, 128, 256, 512], 256),
        ]:
            points = [r for r in read(file) if r["domain"] == domain]
            check(sorted(float(r[col]) for r in points) == grid, file)
            for r in points:
                if float(r[col]) == default:
                    close(r["NDCG@10"], baseline)
                else:
                    close(r["delta_ndcg10_pp"], 100 * (float(r["NDCG@10"]) - baseline))
        print(f"{domain}: six grids checked, validation default {baseline:.6f}")


if __name__ == "__main__":
    main()
