# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Validate sparse push/pull BFS against the existing dense NumPy reference."""

import argparse
import importlib
from types import ModuleType

import numpy as np
import torch
from bfs_inputs import to_csc, to_csr

from hpcagent_bench import config
from hpcagent_bench.categories import Preset
from hpcagent_bench.frameworks.benchmark import Benchmark

FORMATS = {"push": to_csr, "pull": to_csc}
VERSIONS = {
    "push/baseline": "push.bfs_triton_graphblast",
    "pull/baseline": "pull.bfs_triton_graphblast",
    "push/opt1": "push.bfs_triton_opt1",
    "push/opt2": "push.bfs_triton_opt2",
    "push/opt3": "push.bfs_triton_opt3",
}


def load_inputs(preset: Preset, seed: int) -> tuple[Benchmark, dict, np.ndarray]:
    bench = Benchmark("bfs")
    data = bench.get_data(preset=preset, input_seed=seed)
    reference = importlib.import_module(bench.impl_module("numpy"))
    expected = data["level"].copy()
    reference.bfs(data["graph"], expected, int(data["N"]))
    return bench, data, expected


def prepare_version(
    bench: Benchmark, data: dict, version: str
) -> tuple[ModuleType, torch.Tensor, torch.Tensor, torch.Tensor]:
    direction = version.split("/")[0]
    print(f"Preparing {direction}: {'CSR' if direction == 'push' else 'CSC'}")
    rowptr, colidx = FORMATS[direction](data["graph"])
    print(f"Vertices: {data['N']}; directed edges: {colidx.size}")
    package = bench.impl_module().rsplit(".", 1)[0]
    module = importlib.import_module(f"{package}.{VERSIONS[version]}")
    return (
        module,
        torch.from_numpy(rowptr).cuda(),
        torch.from_numpy(colidx).cuda(),
        torch.from_numpy(data["level"]).cuda(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("S", "M", "L", "XL"), default="M")
    parser.add_argument("--direction", choices=("push", "pull", "both"), default="both")
    parser.add_argument("--version", default="baseline")
    parser.add_argument("--seed", type=int, default=config.current().seeds.input_dist)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--profile", action="store_true", help="Profile only the last call using CUDA profiler markers."
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    directions = tuple(FORMATS) if args.direction == "both" else (args.direction,)
    for direction in directions:
        if f"{direction}/{args.version}" not in VERSIONS:
            parser.error(f"Unknown BFS version: {direction}/{args.version}")
    print(f"BFS: {args.preset}, seed {args.seed}")
    bench, data, expected = load_inputs(Preset[args.preset], args.seed)
    n = int(data["N"])
    for direction in directions:
        name = f"{direction}/{args.version}"
        module, rowptr, colidx, source_levels = prepare_version(bench, data, name)

        for call in range(args.repeat):
            level = source_levels.clone()
            profiling = args.profile and call == args.repeat - 1
            if profiling:
                torch.cuda.synchronize()
                torch.cuda.profiler.start()
            module.bfs(rowptr, colidx, level, n)
            if profiling:
                torch.cuda.synchronize()
                torch.cuda.profiler.stop()
            np.testing.assert_array_equal(
                level.cpu().numpy(), expected, err_msg=f"{name}, call {call + 1}: BFS levels differ"
            )
        print(f"{name}: {args.preset}, seed {args.seed}, validation passed ({args.repeat} calls).")


if __name__ == "__main__":
    main()
