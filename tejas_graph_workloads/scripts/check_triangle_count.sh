#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

# Usage: bash tejas_graph_workloads/scripts/check_triangle_count.sh [M]
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/environment.sh"

preset="${1:-M}"
exec python -u tejas_graph_workloads/scripts/check_triangle_count.py --preset "$preset"
