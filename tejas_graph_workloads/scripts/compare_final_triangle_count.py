# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fill the prepared graph-statistics CSV with validated final-implementation timings."""

import argparse
import csv
import os
from pathlib import Path
from statistics import median

from check_triangle_count import TriangleVersions

from hpcagent_bench.categories import Preset
from hpcagent_bench.frameworks.benchmark import Benchmark
from hpcagent_bench.frameworks.test import Test

CSV_PATH = Path(__file__).resolve().parents[1] / "results/triangle_count/compare_L_XL_seeds0-4.csv"
VERSIONS = ("baseline", "edge_parallel/final", "vertex_parallel/final")
REPEAT = 30
WARMUP = 5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    args = parser.parse_args()
    with args.csv.open(newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fields = reader.fieldnames

    os.environ["HPCAGENT_BENCH_MEASUREMENT_WARMUP"] = str(WARMUP)
    for row in rows:
        os.environ["HPCAGENT_BENCH_SEEDS_INPUT_DIST"] = row["seed"]
        preset = Preset[row["workload"]]
        bench = Benchmark("triangle_count")
        # Test materializes one graph for the reference and all three versions.
        results = Test(bench, TriangleVersions(VERSIONS)).run(
            preset=preset, validate=True, repeat=REPEAT, ignore_errors=False, datatype="float64"
        )
        if any(not results.get(version, {}).get("validated") for version in VERSIONS):
            raise RuntimeError(f"{row['workload']} seed {row['seed']}: validation failed; timings not saved.")

        baseline, edge, vertex = (median(results[version]["native"]) for version in VERSIONS)
        row.update(
            baseline_ms=f"{baseline:.3f}",
            edge_speedup=f"{baseline / edge:.3f}",
            vertex_speedup=f"{baseline / vertex:.3f}",
            vertex_to_edge_ratio=f"{vertex / edge:.3f}",
        )
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(
            f"{row['workload']} seed {row['seed']}: baseline {baseline:.3f} ms, "
            f"edge {baseline / edge:.3f}x, vertex {baseline / vertex:.3f}x",
            flush=True,
        )
    print(f"Saved {args.csv}")


if __name__ == "__main__":
    main()
