#!/usr/bin/env bash
# Run inside an allocated GPU session; pass --preset and --repeat to the comparison.
set -eo pipefail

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

export HPCAGENT_BENCH_GRADING_SEAL=false
export HPCAGENT_BENCH_SEEDS_INPUT_DIST=0

exec python triton_profiling_results/compare_triangle_count.py "$@"
