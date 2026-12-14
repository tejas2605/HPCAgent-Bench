# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Benchmark triangle-count and sparse BFS versions using GPU events."""

import argparse
import importlib
from pathlib import Path
from statistics import median

import numpy as np
import torch
from check_triangle_count import VERSIONS, TriangleVersions

from hpcagent_bench import config
from hpcagent_bench.categories import Preset
from hpcagent_bench.frameworks.benchmark import Benchmark
from hpcagent_bench.frameworks.test import Test

ROOT = Path(__file__).resolve().parents[1]


def benchmark_triangle_count(args: argparse.Namespace) -> None:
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
    output = ROOT / "results/triangle_count" / version.parent / f"compare_{preset}_{version.name}.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    samples = "\n".join(
        f"{name} samples (ms): " + ", ".join(f"{value:.6f}" for value in results[name]["native"]) for name in names
    )
    output.write_text(summary + "\n" + samples + "\n")
    print(f"Saved {output}")


def benchmark_bfs(args: argparse.Namespace) -> None:
    from check_bfs import VERSIONS as BFS_VERSIONS
    from check_bfs import load_inputs, prepare_version

    seed = config.current().seeds.input_dist
    direction = Path(args.version).parent.name
    print(f"BFS: {args.preset}, seed {seed}, {args.version}")
    bench, data, expected = load_inputs(Preset[args.preset], seed)
    module, inputs, source_levels = prepare_version(bench, data, args.version)
    n = int(data["N"])
    level = source_levels.clone()
    selected = Path(args.version).name
    implementations = {selected: (module.bfs, inputs)}
    if direction == "hybrid":
        package = bench.impl_module().rsplit(".", 1)[0]
        push = importlib.import_module(f"{package}.{BFS_VERSIONS['push/baseline']}")
        pull = importlib.import_module(f"{package}.{BFS_VERSIONS['pull/baseline']}")
        implementations = {
            "push/baseline": (push.bfs, inputs[:2]),
            "pull/baseline": (pull.bfs, inputs[2:]),
            **implementations,
        }
    elif selected != "baseline":
        package = bench.impl_module().rsplit(".", 1)[0]
        baseline = importlib.import_module(f"{package}.{BFS_VERSIONS[f'{direction}/baseline']}")
        implementations = {"baseline": (baseline.bfs, inputs), **implementations}
    if args.compare_init:
        original = importlib.import_module(bench.impl_module("triton"))
        graph = torch.from_numpy(data["graph"]).cuda()
        implementations = {"init": (original.bfs, (graph,)), **implementations}

    warmup = 5
    for kernel, call_inputs in implementations.values():
        for _ in range(warmup):
            level.copy_(source_levels)
            kernel(*call_inputs, level, n)
        np.testing.assert_array_equal(level.cpu().numpy(), expected)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = {name: [] for name in implementations}
    order = tuple(implementations)
    for repetition in range(args.repeat):
        rotation = repetition % len(order)
        for name in order[rotation:] + order[:rotation]:
            kernel, call_inputs = implementations[name]
            level.copy_(source_levels)
            start.record()
            kernel(*call_inputs, level, n)
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end))
            np.testing.assert_array_equal(level.cpu().numpy(), expected, err_msg=name)

    summary = (
        f"BFS: {args.preset}, {torch.cuda.get_device_name()}\n"
        f"Implementation: {args.version}; input seed: {seed}; graph/level dtype: int64\n"
        f"Vertices: {n}; directed edges: {inputs[1].numel()}; BFS levels: {int(expected.max()) + 1}\n"
        f"Warm-up calls per version: {warmup}; timed calls per version: {args.repeat}\n"
        "GPU-event medians per complete call, including internal allocations and frontier reductions.\n"
        "Excludes generation, CSR/CSC construction, transfers, input reset and compilation.\n"
    )
    for name, values in samples.items():
        summary += f"{name}: {median(values):.6f} ms\n"
    if direction == "hybrid":
        for name in ("push/baseline", "pull/baseline"):
            summary += f"Speedup over {name}: {median(samples[name]) / median(samples[selected]):.3f}x\n"
        summary += "All versions use the same graph and shared CSR/CSC inputs. Timing order rotates.\n"
    elif selected != "baseline":
        summary += f"Speedup over baseline: {median(samples['baseline']) / median(samples[selected]):.3f}x\n"
    if args.compare_init:
        summary += f"Speedup over init: {median(samples['init']) / median(samples[selected]):.3f}x\n"
        summary += "init uses dense storage; sparse versions use preconverted CSR/CSC. Timing order rotates.\n"
    preset = args.preset if seed == 0 else f"{args.preset}_seed{seed}"
    if args.compare_init:
        filename = f"compare_{preset}_{selected}_vs_init.txt"
    elif selected == "baseline":
        filename = f"time_{preset}_baseline.txt"
    else:
        filename = f"compare_{preset}_{selected}.txt"
    output = ROOT / "results/bfs" / direction / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    raw = "\n".join(
        f"{name} samples (ms): " + ", ".join(f"{value:.6f}" for value in values) for name, values in samples.items()
    )
    output.write_text(summary + "\n" + raw + "\n")
    print(summary, end="")
    print(f"Validation passed. Saved {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=("triangle_count", "bfs"), default="triangle_count")
    parser.add_argument("--preset", choices=("S", "M", "L", "XL"), default="L")
    parser.add_argument("--version")
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument(
        "--compare-init", action="store_true", help="Compare a BFS version with the original dense Triton."
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.compare_init and args.workload != "bfs":
        parser.error("--compare-init is only supported for bfs")
    versions = [name for name in VERSIONS if name != "baseline"]
    if args.workload == "bfs":
        from check_bfs import VERSIONS as BFS_VERSIONS

        versions = list(BFS_VERSIONS)
    args.version = args.version or ("push/baseline" if args.workload == "bfs" else "edge_parallel/final")
    if args.version not in versions:
        parser.error(f"--version must be one of: {', '.join(versions)}")
    if args.workload == "bfs":
        benchmark_bfs(args)
    else:
        benchmark_triangle_count(args)


if __name__ == "__main__":
    main()
