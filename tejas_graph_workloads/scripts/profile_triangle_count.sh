#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

# Usage: bash tejas_graph_workloads/scripts/profile_triangle_count.sh [L] [edge_parallel/final]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"

preset="${1:-L}"
implementation="${2:-edge_parallel/final}"
ncu="${NCU:-/cluster/data/cuda/x86_64/13.2/bin/ncu}"
checker=(python -u tejas_graph_workloads/scripts/check_triangle_count.py \
    --preset "$preset" --version "$implementation")
# Validate without creating check artifacts before starting the profiling run.
"${checker[@]}"

family="${implementation%/*}"
version="${implementation##*/}"
output="$repo_dir/tejas_graph_workloads/results/triangle_count"
[[ "$implementation" != */* ]] || output="$output/$family"
run_preset="$preset"
[[ "$HPCAGENT_BENCH_SEEDS_INPUT_DIST" == 0 ]] || run_preset="${preset}_seed${HPCAGENT_BENCH_SEEDS_INPUT_DIST}"
output="$output/profile_${run_preset}_${version}"
mkdir -p "$output"

launches="$(python - "$preset" "$output/metadata.txt" "$implementation" <<'PY'
import sys
from pathlib import Path
from hpcagent_bench.categories import Preset
from hpcagent_bench.frameworks.benchmark import Benchmark
from tejas_graph_workloads.scripts.check_triangle_count import version_module

bench = Benchmark("triangle_count")
parameters = bench.parameters(Preset[sys.argv[1]], None, None)
module = version_module(bench, sys.argv[3])
if hasattr(module.count_intersections if sys.argv[3] != "init" else module.count_triangles, "configs"):
    raise SystemExit("Pin the winning configuration and disable autotuning before profiling.")
edges = parameters["NE"]
if sys.argv[3] == "edge_parallel/final":
    edges = (edges + module.EDGES_PER_CTA - 1) // module.EDGES_PER_CTA
elif sys.argv[3] == "vertex_parallel/final":
    edges = parameters["NV"]
Path(sys.argv[2]).write_text(f"preset={sys.argv[1]} NV={parameters['NV']} NE={parameters['NE']}\n")
launches = 1  # init counts and reduces in one launch.
if sys.argv[3] != "init":
    launches = 2
    while edges > 256:
        edges = (edges + 255) // 256
        launches += 1
print(launches)
PY
)"

{
    printf 'implementation=%s input_seed=%s graph_dtype=int64 kernels_per_call=%s\n' \
        "$implementation" "$HPCAGENT_BENCH_SEEDS_INPUT_DIST" "$launches"
    git rev-parse HEAD
    python --version
    python -c 'from importlib.metadata import version; print(" ".join(f"{p}={version(p)}" for p in ("torch", "triton", "numpy")))'
    nvidia-smi --query-gpu=name,driver_version --format=csv
    "$ncu" --version
} >> "$output/metadata.txt"

# Skip the first complete call; capture counting and every reduction stage of
# the next call. The kernel filter excludes CPU-reference and setup operations.
"$ncu" --target-processes all --set detailed \
    --section SchedulerStats --section WarpStateStats \
    --section InstructionStats --section MemoryWorkloadAnalysis_Tables \
    --kernel-name 'regex:count_intersections|sum_counts|count_triangles' \
    --launch-skip "$launches" --launch-count "$launches" \
    --force-overwrite --export "$output/triangle_count" \
    "${checker[@]}"

report="$output/triangle_count.ncu-rep"
[[ -f "$report" ]] || report="${report}z"
"$ncu" --import "$report" --page details > "$output/details.txt"
echo "Profiling evidence saved to $output"
