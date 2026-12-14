# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# Copyright 2015-2019 The Regents of the University of California (GraphBLAST).
# SPDX-License-Identifier: GPL-3.0-or-later

"""Direction-optimizing push-pull BFS.

Select the direction from frontier size using the pinned push opt3 and pull
opt2 mappings. Share discovery flags and compact every next frontier to support
switching in either direction. CSR and CSC construction precede traversal.

Source: GraphBLAST (Apache-2.0), commit f56f9677276c574c6fe4f1cc104d51f13717e165,
graphblas/algorithm/bfs.hpp. https://github.com/gunrock/graphblast
"""

import torch
import triton
import triton.language as tl


@triton.jit
def prepare_frontier(
    level,
    frontier_ids,
    frontier,
    next_frontier,
    count,
    N: tl.constexpr,
    depth,
    PUSH: tl.constexpr,
    FIRST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    if PUSH:
        tl.store(next_frontier + offsets, 0, mask=valid)
        if FIRST:
            current = tl.load(level + offsets, mask=valid, other=-1)
            source = tl.max(tl.where(valid & (current == 0), offsets, -1), axis=0)
            if source >= 0:
                tl.store(frontier_ids, source)
    else:
        current = tl.load(level + offsets, mask=valid, other=-1)
        tl.store(frontier + offsets, current == depth, mask=valid)
    if tl.program_id(0) == 0:
        tl.store(count, 0)


@triton.jit
def expand_push(rowptr, colidx, level, frontier_ids, next_frontier, TILE: tl.constexpr, SPLIT: tl.constexpr):
    frontier_idx = tl.program_id(0)
    split_id = tl.program_id(1)
    vertex = tl.load(frontier_ids + frontier_idx)
    begin = tl.load(rowptr + vertex)
    end = tl.load(rowptr + vertex + 1)
    lanes = tl.arange(0, TILE)
    for start in range(begin + split_id * TILE, end, SPLIT * TILE):
        offsets = start + lanes
        valid = offsets < end
        neighbours = tl.load(colidx + offsets, mask=valid, other=0)
        previous = tl.load(level + neighbours, mask=valid, other=0)
        tl.atomic_or(next_frontier + neighbours, 1, mask=valid & (previous == -1), sem="relaxed", scope="gpu")


@triton.jit
def expand_pull(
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


def bfs(csr_rowptr, csr_colidx, csc_rowptr, csc_colidx, level, N):
    """Update int64 BFS levels from a single depth-0 source.

    All other level entries initially contain -1.

    CSR describes outgoing adjacency lists.
    CSC describes incoming adjacency lists.

    Both sparse representations must describe the same graph.
    """
    N = int(N)
    assert 0 < N <= 2**31 - 1
    remaining = N - 1
    frontier_count = 1
    frontier_ids = torch.empty((N,), device=level.device, dtype=torch.int32)
    frontier = torch.empty_like(frontier_ids)
    next_frontier = torch.empty_like(frontier_ids)
    count = torch.empty((), device=level.device, dtype=torch.int32)
    block = 256
    grid = (triton.cdiv(N, block),)
    for depth in range(N):
        use_push = frontier_count == 1 or frontier_count * 32 < N
        prepare_frontier[grid](
            level,
            frontier_ids,
            frontier,
            next_frontier,
            count,
            N,
            depth,
            PUSH=use_push,
            FIRST=depth == 0,
            BLOCK=block,
            num_warps=4,
        )
        if use_push:
            tile = 128
            split = 16 if frontier_count < 128 else 1
            expand_push[frontier_count, split](
                csr_rowptr, csr_colidx, level, frontier_ids, next_frontier, TILE=tile, SPLIT=split, num_warps=4
            )
        else:
            lanes = 8
            groups = 8
            expand_pull[triton.cdiv(N, groups),](
                csc_rowptr, csc_colidx, level, frontier, next_frontier, N, LANES=lanes, GROUPS=groups, num_warps=2
            )
        update_levels[grid](level, next_frontier, frontier_ids, count, N, depth, BLOCK=block, num_warps=4)
        frontier_count = count.item()
        remaining -= frontier_count
        if frontier_count == 0 or remaining == 0:
            break
