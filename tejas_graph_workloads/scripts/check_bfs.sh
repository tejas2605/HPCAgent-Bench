#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

# Usage: bash tejas_graph_workloads/scripts/check_bfs.sh [M] [push|pull|both] [seed]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"

preset="${1:-M}"
direction="${2:-both}"
seed="${3:-$HPCAGENT_BENCH_SEEDS_INPUT_DIST}"
exec python -u tejas_graph_workloads/scripts/check_bfs.py \
    --preset "$preset" --direction "$direction" --seed "$seed"
