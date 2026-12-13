#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

# Usage: bash tejas_graph_workloads/scripts/profile_graph.sh [triangle_count|bfs] [L] [version]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"

workload="${1:-triangle_count}"
preset="${2:-L}"
implementation="${3:-edge_parallel/final}"
ncu="${NCU:-/cluster/data/cuda/x86_64/13.2/bin/ncu}"
if [[ "$workload" == bfs ]]; then
    implementation="${3:-push/baseline}"
    case "$implementation" in
        push/baseline|pull/baseline) ;;
        *) echo "BFS version must be push/baseline or pull/baseline." >&2; exit 1 ;;
    esac
    # Save ordinary event timings before profiling, without Nsight overhead.
    python -u tejas_graph_workloads/scripts/benchmark_graph.py \
        --workload bfs --preset "$preset" --version "$implementation" --repeat 30
    checker=(python -u tejas_graph_workloads/scripts/check_bfs.py \
        --preset "$preset" --direction "${implementation%/*}" --repeat 2 --profile)
    kernel_filter='regex:prepare_frontier|expand_frontier|update_levels'
elif [[ "$workload" == triangle_count ]]; then
    checker=(python -u tejas_graph_workloads/scripts/check_triangle_count.py \
        --preset "$preset" --version "$implementation")
    "${checker[@]}"
    kernel_filter='regex:count_intersections|sum_counts|count_triangles'
else
    echo "Workload must be triangle_count or bfs." >&2
    exit 1
fi

family="${implementation%/*}"
version="${implementation##*/}"
output="$repo_dir/tejas_graph_workloads/results/$workload"
[[ "$implementation" != */* ]] || output="$output/$family"
run_preset="$preset"
[[ "$HPCAGENT_BENCH_SEEDS_INPUT_DIST" == 0 ]] || run_preset="${preset}_seed${HPCAGENT_BENCH_SEEDS_INPUT_DIST}"
output="$output/profile_${run_preset}_${version}"
mkdir -p "$output"

launches="$(python - "$workload" "$preset" "$output/metadata.txt" "$implementation" <<'PY'
import sys
from pathlib import Path
from hpcagent_bench.categories import Preset
from hpcagent_bench.frameworks.benchmark import Benchmark
from tejas_graph_workloads.scripts.check_triangle_count import version_module

workload, preset, metadata, implementation = sys.argv[1:]
bench = Benchmark(workload)
parameters = bench.parameters(Preset[preset], None, None)
if workload == "bfs":
    Path(metadata).write_text(f"preset={preset} N={parameters['N']}\n")
    print(0)  # BFS uses profiler API markers instead of a fixed launch count.
    raise SystemExit
module = version_module(bench, implementation)
if hasattr(module.count_intersections if implementation != "init" else module.count_triangles, "configs"):
    raise SystemExit("Pin the winning configuration and disable autotuning before profiling.")
edges = parameters["NE"]
if implementation == "edge_parallel/final":
    edges = (edges + module.EDGES_PER_CTA - 1) // module.EDGES_PER_CTA
elif implementation == "vertex_parallel/final":
    edges = parameters["NV"]
Path(metadata).write_text(f"preset={preset} NV={parameters['NV']} NE={parameters['NE']}\n")
launches = 1  # init counts and reduces in one launch.
if implementation != "init":
    launches = 2
    while edges > 256:
        edges = (edges + 255) // 256
        launches += 1
print(launches)
PY
)"

{
    printf 'implementation=%s input_seed=%s graph_dtype=int64\n' \
        "$implementation" "$HPCAGENT_BENCH_SEEDS_INPUT_DIST"
    if [[ "$workload" == bfs ]]; then
        echo 'profile_scope=one_complete_call after_one_warmup'
    else
        printf 'kernels_per_call=%s\n' "$launches"
    fi
    git rev-parse HEAD
    python --version
    python -c 'from importlib.metadata import version; print(" ".join(f"{p}={version(p)}" for p in ("torch", "triton", "numpy")))'
    nvidia-smi --query-gpu=name,driver_version --format=csv
    "$ncu" --version
} >> "$output/metadata.txt"

capture=(--launch-skip "$launches" --launch-count "$launches")
if [[ "$workload" == bfs ]]; then
    capture=(--profile-from-start off)
fi
# BFS markers capture every level of the final call; triangle count skips one
# complete warmup call. Setup and reference work are outside both captures.
"$ncu" --target-processes all --set detailed \
    --section SchedulerStats --section WarpStateStats \
    --section InstructionStats --section MemoryWorkloadAnalysis_Tables \
    --kernel-name "$kernel_filter" "${capture[@]}" \
    --force-overwrite --export "$output/$workload" \
    "${checker[@]}"

report="$output/$workload.ncu-rep"
[[ -f "$report" ]] || report="${report}z"
"$ncu" --import "$report" --page details > "$output/details.txt"
echo "Profiling evidence saved to $output"
