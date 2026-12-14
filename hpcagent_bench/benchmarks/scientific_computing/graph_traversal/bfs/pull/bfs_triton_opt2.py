# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# Copyright 2015-2019 The Regents of the University of California (GraphBLAST).
# SPDX-License-Identifier: GPL-3.0-or-later

"""Adaptive subwarp mapping for pull BFS.

Large frontiers often match within a few incoming adjacency entries.
Process multiple destinations per CTA with eight-lane subwarps and masked
early termination, retaining opt1's one-warp mapping for small frontiers.

Source: GraphBLAST (Apache-2.0), commit f56f9677276c574c6fe4f1cc104d51f13717e165,
graphblas/algorithm/bfs.hpp. https://github.com/gunrock/graphblast
"""

import torch
import triton
import triton.language as tl

from .bfs_triton_opt1 import expand_frontier, prepare_frontier, update_levels


LANES = 8
NUM_WARPS = 2
GROUPS = 32 * NUM_WARPS // LANES


# To retune, uncomment the decorator and omit LANES, GROUPS and num_warps at launch.
# @triton.autotune(
#     configs=[
#         triton.Config({"LANES": lanes, "GROUPS": 32 * warps // lanes}, num_warps=warps)
#         for lanes in (1, 2, 4, 8, 16, 32)
#         for warps in (1, 2, 4)
#     ],
#     key=["N"],
# )
@triton.jit
def expand_frontier_subwarp(
    rowptr, colidx, level, frontier, next_frontier, N: tl.constexpr, LANES: tl.constexpr, GROUPS: tl.constexpr
):
    vertices = tl.program_id(0) * GROUPS + tl.arange(0, GROUPS)
    valid_vertex = vertices < N
    previous = tl.load(level + vertices, mask=valid_vertex, other=0)
    unvisited = valid_vertex & (previous == -1)
    begin = tl.load(rowptr + vertices, mask=unvisited, other=0)
    end = tl.load(rowptr + vertices + 1, mask=unvisited, other=0)
    lanes = tl.arange(0, LANES)
    start = begin
    reached = tl.full((GROUPS,), False, tl.int1)
    searching = unvisited & (start < end)

    while tl.max(searching.to(tl.int32), axis=0) != 0:
        offsets = start[:, None] + lanes[None, :]
        valid = searching[:, None] & (offsets < end[:, None])
        neighbours = tl.load(colidx + offsets, mask=valid, other=0)
        active = tl.load(frontier + neighbours, mask=valid, other=0)
        found = tl.max((valid & (active != 0)).to(tl.int32), axis=1) != 0
        reached = reached | found
        start += LANES
        searching = unvisited & ~reached & (start < end)

    tl.store(next_frontier + vertices, reached.to(tl.int32), mask=valid_vertex)


def bfs(rowptr, colidx, level, N):
    """Update int64 levels from one supplied depth-0 source using incoming CSC."""
    N = int(N)
    remaining = N - 1
    frontier_count = 1
    frontier = torch.empty((N,), device=level.device, dtype=torch.int32)
    next_frontier = torch.empty_like(frontier)
    count = torch.empty((), device=level.device, dtype=torch.int32)

    block = 256
    grid = (triton.cdiv(N, block),)
    for depth in range(N):
        prepare_frontier[grid](level, frontier, count, N, depth, BLOCK=block, num_warps=4)
        if frontier_count * 32 < N:
            expand_frontier[(N,)](rowptr, colidx, level, frontier, next_frontier, num_warps=1)
        else:
            expand_frontier_subwarp[lambda meta: (triton.cdiv(N, meta["GROUPS"]),)](
                rowptr,
                colidx,
                level,
                frontier,
                next_frontier,
                N,
                LANES=LANES,
                GROUPS=GROUPS,
                num_warps=NUM_WARPS,
            )
        update_levels[grid](level, next_frontier, count, N, depth, BLOCK=block, num_warps=4)
        frontier_count = count.item()
        remaining -= frontier_count
        if frontier_count == 0 or remaining == 0:
            break
