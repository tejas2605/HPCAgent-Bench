#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

# Usage: bash tejas_graph_workloads/scripts/check_triangle_count.sh [M] [baseline|edge_parallel/opt1|vertex_parallel/final]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"

preset="${1:-M}"
implementation="${2:-baseline}"
exec python -u tejas_graph_workloads/scripts/check_triangle_count.py \
    --preset "$preset" --version "$implementation"
