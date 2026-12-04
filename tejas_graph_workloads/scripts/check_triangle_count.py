# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Validate the GraphBLAST-derived Triton baseline using the repository framework."""

import argparse

from hpcagent_bench.categories import Preset
from hpcagent_bench.frameworks.benchmark import Benchmark
from hpcagent_bench.frameworks.framework import KernelImpl, load_impl
from hpcagent_bench.frameworks.test import Test
from hpcagent_bench.frameworks.triton_framework import TritonFramework


class GraphblastBaseline(TritonFramework):
    def __init__(self) -> None:
        super().__init__("triton")

    def implementations(self, bench: Benchmark) -> list[tuple[KernelImpl, str]]:
        return [(load_impl(bench, "triton_graphblast"), "graphblast_triton")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("S", "M", "L", "XL"), default="M")
    parser.add_argument("--repeat", type=int, default=3, help="Calls for later-call validation (default: 3).")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive for later-call validation")

    bench = Benchmark("triangle_count")
    preset = Preset[args.preset]
    results = Test(bench, GraphblastBaseline()).run(
        preset=preset,
        validate=True,
        repeat=args.repeat,
        ignore_errors=False,
        datatype="float64",
    )
    if not results.get("graphblast_triton", {}).get("validated"):
        raise SystemExit("Baseline validation failed.")
    print(f"GraphBLAST-derived Triton baseline: {args.preset} validation passed.")


if __name__ == "__main__":
    main()
