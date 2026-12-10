# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Validate a triangle-count version using the repository framework."""

import argparse
import importlib
from types import ModuleType

from hpcagent_bench.categories import Preset
from hpcagent_bench.frameworks.benchmark import Benchmark
from hpcagent_bench.frameworks.framework import KernelImpl
from hpcagent_bench.frameworks.test import Test
from hpcagent_bench.frameworks.triton_framework import TritonFramework

VERSIONS = {
    "baseline": "triangle_count_triton_graphblast",
    "init": "triangle_count_triton",
    **{
        f"{family}/{version}": f"{family}.triangle_count_triton_{version}"
        for family, count in (("edge_parallel", 4), ("vertex_parallel", 5))
        for version in [*(f"opt{number}" for number in range(1, count + 1)), "final"]
    },
}


def version_module(bench: Benchmark, version: str) -> ModuleType:
    package = bench.impl_module().rsplit(".", 1)[0]
    return importlib.import_module(f"{package}.{VERSIONS[version]}")


class TriangleVersions(TritonFramework):
    def __init__(self, versions: tuple[str, ...]) -> None:
        super().__init__("triton")
        self.versions = versions

    def implementations(self, bench: Benchmark) -> list[tuple[KernelImpl, str]]:
        return [(getattr(version_module(bench, name), bench.spec.func_name), name) for name in self.versions]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("S", "M", "L", "XL"), default="M")
    parser.add_argument("--version", choices=VERSIONS, default="baseline")
    parser.add_argument("--repeat", type=int, default=3, help="Calls for later-call validation (default: 3).")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive for later-call validation")

    bench = Benchmark("triangle_count")
    preset = Preset[args.preset]
    results = Test(bench, TriangleVersions((args.version,))).run(
        preset=preset,
        validate=True,
        repeat=args.repeat,
        ignore_errors=False,
        datatype="float64",
    )
    if not results.get(args.version, {}).get("validated"):
        raise SystemExit(f"{args.version} validation failed.")
    print(f"{args.version}: {args.preset} validation passed.")


if __name__ == "__main__":
    main()
