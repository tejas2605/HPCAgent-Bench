#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

# Usage: bash tejas_graph_workloads/scripts/check_bfs.sh [M] [push|pull|both|push/opt1|push/opt2] [seed]
set -eo pipefail

# A core dump lands in the crashing process's CWD (the checkout) and Slurm propagates the
# SUBMITTER's core limit, so the floor has to be set here.
ulimit -c 0
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"

preset="${1:-M}"
implementation="${2:-both}"
direction="${implementation%%/*}"
version=baseline
if [[ "$implementation" == */* ]]; then
    version="${implementation##*/}"
fi
seed="${3:-$HPCAGENT_BENCH_SEEDS_INPUT_DIST}"
exec python -u tejas_graph_workloads/scripts/check_bfs.py \
    --preset "$preset" --direction "$direction" --version "$version" --seed "$seed"
