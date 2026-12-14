# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# Copyright 2015-2019 The Regents of the University of California (GraphBLAST).
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compact-frontier push BFS.

The baseline launches a CTA for every vertex, including inactive vertices.
Use a compact frontier to launch one warp per active vertex, and fuse frontier
compaction into level updates with a prefix sum and the discovery counter.
Retain dense discovery flags, atomic OR deduplication and baseline termination.

Source: GraphBLAST (Apache-2.0), commit f56f9677276c574c6fe4f1cc104d51f13717e165,
graphblas/algorithm/bfs.hpp. https://github.com/gunrock/graphblast
"""

import torch
import triton
import triton.language as tl


@triton.jit
def prepare_frontier(
    level, frontier_ids, next_frontier, count, N: tl.constexpr, FIRST: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    tl.store(next_frontier + offsets, 0, mask=valid)
    if tl.program_id(0) == 0:
        tl.store(count, 0)

    if FIRST:
        current = tl.load(level + offsets, mask=valid, other=-1)
        source = tl.max(tl.where(valid & (current == 0), offsets, -1), axis=0)
        if source >= 0:
            tl.store(frontier_ids, source)


@triton.jit
def expand_frontier(rowptr, colidx, level, frontier_ids, next_frontier):
    vertex = tl.load(frontier_ids + tl.program_id(0))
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
def update_levels(level, next_frontier, frontier_ids, count, N: tl.constexpr, depth, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    reached = tl.load(next_frontier + offsets, mask=valid, other=0)
    discovered = valid & (reached != 0)
    flags = discovered.to(tl.int32)
    tl.store(level + offsets, depth + 1, mask=discovered)

    positions = tl.cumsum(flags, axis=0) - 1
    block_count = tl.sum(flags, axis=0)
    base = tl.atomic_add(count, block_count)
    tl.store(frontier_ids + base + positions, offsets, mask=discovered)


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
        expand_frontier[(frontier_count,)](rowptr, colidx, level, frontier_ids, next_frontier, num_warps=1)
        update_levels[grid](level, next_frontier, frontier_ids, count, N, depth, BLOCK=block, num_warps=4)
        frontier_count = count.item()
        remaining -= frontier_count
        if frontier_count == 0 or remaining == 0:
            break
