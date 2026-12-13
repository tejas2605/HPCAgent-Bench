# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# Copyright 2015-2019 The Regents of the University of California (GraphBLAST).
# SPDX-License-Identifier: GPL-3.0-or-later

"""GraphBLAST-style pull BFS on incoming CSC with implicit adjacency ones.

One warp per unvisited destination scans its incoming neighbours and reduces
their frontier membership with Boolean OR. Full lists are scanned without
early exit. A final kernel assigns the next depth and counts discoveries.

Source: GraphBLAST (Apache-2.0), commit f56f9677276c574c6fe4f1cc104d51f13717e165,
graphblas/algorithm/bfs.hpp. https://github.com/gunrock/graphblast

Adaptations: fixed pull direction, bitmap frontiers rebuilt from int64 levels,
source depth 0 and unvisited -1. This reproduces the BFS formulation, not the
GraphBLAST CUDA backend. CSC construction is outside the traversal call.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def prepare_frontier(level, frontier, count, N: tl.constexpr, depth, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    current = tl.load(level + offsets, mask=valid, other=-1)
    tl.store(frontier + offsets, current == depth, mask=valid)
    if tl.program_id(0) == 0:
        tl.store(count, 0)


@triton.jit
def expand_frontier(rowptr, colidx, level, frontier, next_frontier):
    vertex = tl.program_id(0)
    reached = tl.full((32,), False, tl.int1)
    if tl.load(level + vertex) == -1:
        begin = tl.load(rowptr + vertex)
        end = tl.load(rowptr + vertex + 1)
        lanes = tl.arange(0, 32)

        for start in range(begin, end, 32):
            offsets = start + lanes
            valid = offsets < end
            neighbours = tl.load(colidx + offsets, mask=valid, other=0)
            active = tl.load(frontier + neighbours, mask=valid, other=0)
            reached = reached | (active != 0)

    tl.store(next_frontier + vertex, tl.sum(reached.to(tl.int32), axis=0) > 0)


@triton.jit
def update_levels(level, next_frontier, count, N: tl.constexpr, depth, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    reached = tl.load(next_frontier + offsets, mask=valid, other=0)
    tl.store(level + offsets, depth + 1, mask=valid & (reached != 0))
    tl.atomic_add(count, tl.sum(reached, axis=0))


def bfs(rowptr, colidx, level, N):
    """Update int64 levels from the supplied depth-0 source; other entries start at -1.

    rowptr and colidx describe CSC columns, equivalently CSR rows of the transpose.
    """
    N = int(N)
    remaining = N - 1
    frontier = torch.empty((N,), device=level.device, dtype=torch.int32)
    next_frontier = torch.empty_like(frontier)
    count = torch.empty((), device=level.device, dtype=torch.int32)

    block = 256
    grid = (triton.cdiv(N, block),)
    for depth in range(N):
        prepare_frontier[grid](level, frontier, count, N, depth, BLOCK=block, num_warps=4)
        expand_frontier[(N,)](rowptr, colidx, level, frontier, next_frontier, num_warps=1)
        update_levels[grid](level, next_frontier, count, N, depth, BLOCK=block, num_warps=4)
        discovered = count.item()
        remaining -= discovered
        if discovered == 0 or remaining == 0:
            break
