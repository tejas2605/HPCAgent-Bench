#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

# Usage: bash tejas_graph_workloads/scripts/benchmark_graph.sh [triangle_count|bfs] [L] [version] [30] [--compare-init]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"

workload="${1:-triangle_count}"
implementation="${3:-edge_parallel/final}"
if [[ "$workload" == bfs ]]; then
    implementation="${3:-push/baseline}"
fi
exec python -u tejas_graph_workloads/scripts/benchmark_graph.py \
    --workload "$workload" --preset "${2:-L}" --version "$implementation" --repeat "${4:-30}" "${@:5}"
