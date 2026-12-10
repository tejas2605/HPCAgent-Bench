# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# Copyright 2015-2019 The Regents of the University of California (GraphBLAST).
# SPDX-License-Identifier: GPL-3.0-or-later

"""Edge-parallel work assignment.

The baseline assigns one warp per CTA, limiting occupancy, while assigning multiple
vertices per CTA introduces irregular shared control flow. Instead, distribute
individual edges across warps, eliminating the outer vertex-degree-dependent loop and
enabling finer-grained workload distribution and higher occupancy.
"""

# Source attribution is recorded in the shared baseline.

import torch
import triton
import triton.language as tl

from ..triangle_count_triton_graphblast import sum_counts


@triton.jit
def count_intersections(colidx, esrc, rowptr, edge_counts, NE, EDGES_PER_CTA: tl.constexpr):
    edges = tl.program_id(0) * EDGES_PER_CTA + tl.arange(0, EDGES_PER_CTA)
    valid_edges = edges < NE
    vertex = tl.load(esrc + edges, mask=valid_edges, other=0)
    neighbour = tl.load(colidx + edges, mask=valid_edges, other=0)
    row_begin = tl.load(rowptr + vertex, mask=valid_edges, other=0)
    row_end = tl.load(rowptr + vertex + 1, mask=valid_edges, other=0)
    search_begin = tl.load(rowptr + neighbour, mask=valid_edges, other=0)
    search_end = tl.load(rowptr + neighbour + 1, mask=valid_edges, other=0)
    lanes = tl.arange(0, 32)
    counts = tl.full((EDGES_PER_CTA, 32), 0, tl.int64)
    max_degree = tl.max(row_end - row_begin, axis=0)

    for start in range(0, max_degree, 32):
        offsets = row_begin[:, None] + start + lanes[None, :]
        valid = valid_edges[:, None] & (offsets < row_end[:, None])
        keys = tl.load(colidx + offsets, mask=valid, other=0)
        lo = tl.full((EDGES_PER_CTA, 32), 0, tl.int64) + search_begin[:, None]
        hi = tl.full((EDGES_PER_CTA, 32), 0, tl.int64) + search_end[:, None] - 1
        hit = tl.full((EDGES_PER_CTA, 32), False, tl.int1)

        searching = valid & (lo <= hi)
        while tl.sum(tl.sum(searching.to(tl.int32), axis=1), axis=0) > 0:
            mid = (lo + hi) // 2
            value = tl.load(colidx + mid, mask=searching, other=0)
            hit = hit | (searching & (keys == value))
            lo = tl.where(searching & (keys > value), mid + 1, lo)
            hi = tl.where(searching & (keys < value), mid - 1, hi)
            searching = valid & (lo <= hi) & ~hit

        counts = counts + hit.to(tl.int64)

    tl.store(edge_counts + edges, tl.sum(counts, axis=1), mask=valid_edges)


def triangle_count(colidx, esrc, rowptr, total, NE):
    """Count with one edge per warp and the baseline's final reduction."""
    NE = int(NE)
    if NE == 0:
        total.zero_()
        return

    edge_counts = torch.empty((NE,), device=total.device, dtype=total.dtype)
    num_warps = 2
    edges_per_cta = num_warps
    count_intersections[(triton.cdiv(NE, edges_per_cta),)](
        colidx, esrc, rowptr, edge_counts, NE, EDGES_PER_CTA=edges_per_cta, num_warps=num_warps
    )

    counts = edge_counts
    block = 256
    while NE > block:
        parts = triton.cdiv(NE, block)
        partial_counts = torch.empty((parts,), device=total.device, dtype=total.dtype)
        sum_counts[(parts,)](counts, partial_counts, NE, BLOCK=block, num_warps=4)
        counts = partial_counts
        NE = parts
    sum_counts[(1,)](counts, total, NE, BLOCK=block, num_warps=4)
