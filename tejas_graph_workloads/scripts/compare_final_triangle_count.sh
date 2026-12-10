#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

# Usage: bash tejas_graph_workloads/scripts/compare_final_triangle_count.sh
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"

exec python -u tejas_graph_workloads/scripts/compare_final_triangle_count.py "$@"
