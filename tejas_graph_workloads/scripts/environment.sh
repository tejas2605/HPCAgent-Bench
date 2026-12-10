#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

# Shared setup for scripts run inside a student-cluster GPU allocation.
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"
module load cuda/13.2
source .venv/bin/activate
# Compiled-reference validation imports elftools; version matches uv.lock.
uv pip install --python "$repo_dir/.venv/bin/python" "pyelftools==0.33"
source hpcagent_bench/cluster/env.sh
ulimit -s "$(ulimit -H -s)"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"

export HPCAGENT_BENCH_GRADING_SEAL=false
export HPCAGENT_BENCH_SEEDS_INPUT_DIST="${HPCAGENT_BENCH_SEEDS_INPUT_DIST:-0}"
# Local runs use one CPU-reference slot within the Slurm allocation.
export HPCAGENT_BENCH_JUDGE_CPU_SLOTS_PER_NODE=1
