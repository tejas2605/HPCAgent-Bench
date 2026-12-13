#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

# Usage: bash tejas_graph_workloads/scripts/compare_triangle_count.sh [L] [edge_parallel/final] [30]
set -eo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/benchmark_graph.sh" triangle_count "$@"
