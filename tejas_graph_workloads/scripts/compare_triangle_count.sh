#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

# Usage: bash tejas_graph_workloads/scripts/compare_triangle_count.sh [L] [edge_parallel/final] [30]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"

exec python -u tejas_graph_workloads/scripts/compare_triangle_count.py \
    --preset "${1:-L}" --version "${2:-edge_parallel/final}" --repeat "${3:-30}"
