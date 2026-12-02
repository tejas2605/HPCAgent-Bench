#!/usr/bin/env bash
# Usage: bash triton_profiling_results/profile_triangle_count.sh baseline|opt1|opt2|opt3
# Run inside an allocated GPU session; reruns overwrite reports for that label.
set -eo pipefail

version="${1:-baseline}"
case "$version" in
    baseline|opt1|opt2|opt3) implementation="$version" ;;
    *) echo "Use baseline, opt1, opt2, or opt3." >&2; exit 1 ;;
esac

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Run this script inside an srun GPU allocation." >&2
    exit 1
fi

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
source .venv/bin/activate
module load cuda/13.2
source hpcagent_bench/cluster/env.sh
ulimit -s "$(ulimit -H -s)"

ncu=/cluster/data/cuda/x86_64/13.2/bin/ncu
report_dir="$repo_dir/triton_profiling_results/triangle_count_M_$version"
mkdir -p "$report_dir"

# Use the same input for ordinary timing and both profiling runs.
export HPCAGENT_BENCH_GRADING_SEAL=false
export HPCAGENT_BENCH_SEEDS_INPUT_DIST=0
# Select saved versions or current opt3 explicitly to preserve experiment labels.
benchmark=(python triton_profiling_results/compare_triangle_count.py
    --implementation "$implementation" --preset M)

# Record normal runtime separately from profiler measurements.
"${benchmark[@]}" --repeat 20 2>&1 | tee "$report_dir/benchmark.txt"

for kernel in _count_triangles _sum_counts; do
    # Skip the first matching launch and profile one later invocation.
    "$ncu" \
        --target-processes all \
        --set detailed \
        --kernel-name "regex:${kernel}" \
        --launch-skip 1 \
        --launch-count 1 \
        --force-overwrite \
        --export "$report_dir/$kernel" \
        "${benchmark[@]}" --repeat 3

    # Accept either report extension used by Nsight Compute.
    report_file="$report_dir/$kernel.ncu-rep"
    [[ -f "$report_file" ]] || report_file="${report_file}z"
    # Export compact text summaries while retaining full binary reports.
    "$ncu" --import "$report_file" --page details --print-details header \
        > "$report_dir/$kernel.txt"
done

echo "Reports saved to: $report_dir"
