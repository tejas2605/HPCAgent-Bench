#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

# Usage: bash tejas_graph_workloads/scripts/profile_triangle_count.sh [L]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"

preset="${1:-L}"
ncu="${NCU:-/cluster/data/cuda/x86_64/13.2/bin/ncu}"
checker=(python -u tejas_graph_workloads/scripts/check_triangle_count.py --preset "$preset")
# Validate without creating check artifacts before starting the profiling run.
"${checker[@]}"

output="$repo_dir/tejas_graph_workloads/results/triangle_count/profile_${preset}_baseline"
mkdir -p "$output"

launches="$(python - "$preset" "$output/metadata.txt" <<'PY'
import sys
from pathlib import Path
from hpcagent_bench.categories import Preset
from hpcagent_bench.frameworks.benchmark import Benchmark

parameters = Benchmark("triangle_count").parameters(Preset[sys.argv[1]], None, None)
Path(sys.argv[2]).write_text(f"preset={sys.argv[1]} NV={parameters['NV']} NE={parameters['NE']}\n")
edges = parameters["NE"]
launches = 2
while edges > 256:
    edges = (edges + 255) // 256
    launches += 1
print(launches)
PY
)"

{
    printf 'input_seed=0 graph_dtype=int64 kernels_per_call=%s\n' "$launches"
    git rev-parse HEAD
    python --version
    python -c 'from importlib.metadata import version; print(" ".join(f"{p}={version(p)}" for p in ("torch", "triton", "numpy")))'
    nvidia-smi --query-gpu=name,driver_version --format=csv
    "$ncu" --version
} >> "$output/metadata.txt"

# Skip the first complete call; capture counting and every reduction stage of
# the next call. The kernel filter excludes CPU-reference and setup operations.
"$ncu" --target-processes all --set detailed \
    --kernel-name 'regex:count_intersections|sum_counts' \
    --launch-skip "$launches" --launch-count "$launches" \
    --force-overwrite --export "$output/triangle_count" \
    "${checker[@]}"

report="$output/triangle_count.ncu-rep"
[[ -f "$report" ]] || report="${report}z"
"$ncu" --import "$report" --page details > "$output/details.txt"
echo "Profiling evidence saved to $output"
