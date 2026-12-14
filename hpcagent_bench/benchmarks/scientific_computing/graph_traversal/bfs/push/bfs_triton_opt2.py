# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# Copyright 2015-2019 The Regents of the University of California (GraphBLAST).
# SPDX-License-Identifier: GPL-3.0-or-later

"""Edge-tiled expansion for compact-frontier push BFS.

A small frontier exposes little parallelism with one CTA per active vertex.
Split each adjacency list into disjoint tiles distributed across multiple CTAs.
Use pinned configurations for small and large frontiers, retaining opt1's
frontier compaction, atomic OR and termination conditions.

Source: GraphBLAST (Apache-2.0), commit f56f9677276c574c6fe4f1cc104d51f13717e165,
graphblas/algorithm/bfs.hpp. https://github.com/gunrock/graphblast
"""

import torch
import triton
import triton.language as tl

from .bfs_triton_opt1 import prepare_frontier, update_levels


SMALL_CONFIG = (128, 16, 4)
LARGE_CONFIG = (128, 1, 4)
SMALL_FRONTIER_THRESHOLD = 128


# To retune, uncomment the decorator and omit TILE, SPLIT and num_warps at launch.
# @triton.autotune(
#     configs=[
#         triton.Config({"TILE": tile, "SPLIT": split}, num_warps=tile // 32)
#         for tile in (32, 64, 128)
#         for split in (1, 4, 16, 64)
#     ],
#     key=["N", "FRONTIER_COUNT"],
#     reset_to_zero=["next_frontier"],
# )
@triton.jit
def expand_frontier(
    rowptr, colidx, level, frontier_ids, next_frontier, N, FRONTIER_COUNT, TILE: tl.constexpr, SPLIT: tl.constexpr
):
    vertex = tl.load(frontier_ids + tl.program_id(0))
    begin = tl.load(rowptr + vertex)
    end = tl.load(rowptr + vertex + 1)
    lanes = tl.arange(0, TILE)

    for start in range(begin + tl.program_id(1) * TILE, end, SPLIT * TILE):
        offsets = start + lanes
        valid = offsets < end
        neighbours = tl.load(colidx + offsets, mask=valid, other=0)
        previous = tl.load(level + neighbours, mask=valid, other=0)
        tl.atomic_or(next_frontier + neighbours, 1, mask=valid & (previous == -1))


def bfs(rowptr, colidx, level, N):
    """Traverse outgoing CSR from exactly one supplied depth-0 source; other levels start at -1."""
    N = int(N)
    assert 0 < N <= 2**31 - 1
    remaining = N - 1
    frontier_count = 1
    frontier_ids = torch.empty((N,), device=level.device, dtype=torch.int32)
    next_frontier = torch.empty_like(frontier_ids)
    count = torch.empty((), device=level.device, dtype=torch.int32)

    block = 256
    grid = (triton.cdiv(N, block),)
    for depth in range(N):
        prepare_frontier[grid](
            level, frontier_ids, next_frontier, count, N, FIRST=(depth == 0), BLOCK=block, num_warps=4
        )
        tile, split, warps = SMALL_CONFIG if frontier_count < SMALL_FRONTIER_THRESHOLD else LARGE_CONFIG
        expand_frontier[lambda meta: (frontier_count, meta["SPLIT"])](
            rowptr,
            colidx,
            level,
            frontier_ids,
            next_frontier,
            N,
            frontier_count,
            TILE=tile,
            SPLIT=split,
            num_warps=warps,
        )
        update_levels[grid](level, next_frontier, frontier_ids, count, N, depth, BLOCK=block, num_warps=4)
        frontier_count = count.item()
        remaining -= frontier_count
        if frontier_count == 0 or remaining == 0:
            break
