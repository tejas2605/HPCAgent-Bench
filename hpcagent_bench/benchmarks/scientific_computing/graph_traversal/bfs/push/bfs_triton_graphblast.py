# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# Copyright 2015-2019 The Regents of the University of California (GraphBLAST).
# SPDX-License-Identifier: GPL-3.0-or-later

"""GraphBLAST-style push BFS on outgoing CSR with implicit adjacency ones.

One warp per frontier vertex visits its outgoing edges. Atomic OR combines
discoveries in a separate next-frontier bitmap, masked by the visited levels.
A final kernel assigns the next depth and counts discoveries for termination.

Source: GraphBLAST (Apache-2.0), commit f56f9677276c574c6fe4f1cc104d51f13717e165,
graphblas/algorithm/bfs.hpp. https://github.com/gunrock/graphblast

Adaptations: fixed push direction, bitmap frontiers rebuilt from int64 levels,
source depth 0 and unvisited -1. This reproduces the BFS formulation, not the
GraphBLAST CUDA backend. CSR construction is outside the traversal call.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def prepare_frontier(level, frontier, next_frontier, count, N: tl.constexpr, depth, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    current = tl.load(level + offsets, mask=valid, other=-1)
    tl.store(frontier + offsets, current == depth, mask=valid)
    tl.store(next_frontier + offsets, 0, mask=valid)
    if tl.program_id(0) == 0:
        tl.store(count, 0)


@triton.jit
def expand_frontier(rowptr, colidx, level, frontier, next_frontier):
    vertex = tl.program_id(0)
    if tl.load(frontier + vertex) != 0:
        begin = tl.load(rowptr + vertex)
        end = tl.load(rowptr + vertex + 1)
        lanes = tl.arange(0, 32)

        for start in range(begin, end, 32):
            offsets = start + lanes
            valid = offsets < end
            neighbours = tl.load(colidx + offsets, mask=valid, other=0)
            previous = tl.load(level + neighbours, mask=valid, other=0)
            tl.atomic_or(next_frontier + neighbours, 1, mask=valid & (previous == -1))


@triton.jit
def update_levels(level, next_frontier, count, N: tl.constexpr, depth, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    reached = tl.load(next_frontier + offsets, mask=valid, other=0)
    tl.store(level + offsets, depth + 1, mask=valid & (reached != 0))
    tl.atomic_add(count, tl.sum(reached, axis=0))


def bfs(rowptr, colidx, level, N):
    """Update int64 levels from the supplied depth-0 source; other entries start at -1.

    rowptr and colidx describe outgoing CSR. They are prepared before this call.
    """
    N = int(N)
    remaining = N - 1
    frontier = torch.empty((N,), device=level.device, dtype=torch.int32)
    next_frontier = torch.empty_like(frontier)
    count = torch.empty((), device=level.device, dtype=torch.int32)

    block = 256
    grid = (triton.cdiv(N, block),)
    for depth in range(N):
        prepare_frontier[grid](level, frontier, next_frontier, count, N, depth, BLOCK=block, num_warps=4)
        expand_frontier[(N,)](rowptr, colidx, level, frontier, next_frontier, num_warps=1)
        update_levels[grid](level, next_frontier, count, N, depth, BLOCK=block, num_warps=4)
        discovered = count.item()
        remaining -= discovered
        if discovered == 0 or remaining == 0:
            break
