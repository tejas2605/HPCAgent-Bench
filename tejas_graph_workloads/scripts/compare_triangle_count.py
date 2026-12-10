# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Validate and compare a triangle-count version against the GraphBLAST-derived baseline."""

import argparse
from pathlib import Path
from statistics import median

import torch
from check_triangle_count import VERSIONS, TriangleVersions

from hpcagent_bench import config
from hpcagent_bench.categories import Preset
from hpcagent_bench.frameworks.benchmark import Benchmark
from hpcagent_bench.frameworks.test import Test


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("S", "M", "L", "XL"), default="L")
    parser.add_argument(
        "--version", choices=[name for name in VERSIONS if name != "baseline"], default="edge_parallel/final"
    )
    parser.add_argument("--repeat", type=int, default=30)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    names = ("baseline", args.version)
    bench = Benchmark("triangle_count")
    results = Test(bench, TriangleVersions(names)).run(
        preset=Preset[args.preset],
        validate=True,
        repeat=args.repeat,
        ignore_errors=False,
        datatype="float64",
    )
    if any(not results.get(name, {}).get("validated") for name in names):
        raise SystemExit("Validation failed; no speedup saved.")

    times = {name: median(results[name]["native"]) for name in names}
    summary = (
        f"Triangle count: {args.preset}, {torch.cuda.get_device_name()}\n"
        f"Input seed: {config.current().seeds.input_dist}; graph/count dtype: int64\n"
        f"Warm-up calls: {config.current().measurement.warmup}; timed calls per version: {args.repeat}\n"
        "GPU-event medians per complete call; excludes initialization, transfers, and compilation.\n"
        f"baseline: {times['baseline']:.6f} ms\n"
        f"{args.version}: {times[args.version]:.6f} ms\n"
        f"Speedup over baseline: {times['baseline'] / times[args.version]:.3f}x\n"
    )
    print(summary, end="")

    version = Path(args.version)
    seed = config.current().seeds.input_dist
    preset = args.preset if seed == 0 else f"{args.preset}_seed{seed}"
    output = (
        Path(__file__).resolve().parents[1]
        / "results/triangle_count"
        / version.parent
        / f"compare_{preset}_{version.name}.txt"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    samples = "\n".join(
        f"{name} samples (ms): " + ", ".join(f"{value:.6f}" for value in results[name]["native"]) for name in names
    )
    output.write_text(summary + "\n" + samples + "\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
