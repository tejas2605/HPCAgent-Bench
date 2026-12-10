# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# Copyright 2015-2019 The Regents of the University of California (GraphBLAST).
# SPDX-License-Identifier: GPL-3.0-or-later

"""Group four vertices in each CTA with one logical warp per vertex, using ordinary Triton
and shared loop control.
"""

# Source attribution is recorded in the shared baseline.

import torch
import triton
import triton.language as tl

from ..triangle_count_triton_graphblast import sum_counts


@triton.jit
def count_intersections(colidx, rowptr, edge_counts, NV: tl.constexpr, ROWS: tl.constexpr):
    vertices = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_begin = tl.load(rowptr + vertices, mask=vertices < NV, other=0)
    row_end = tl.load(rowptr + vertices + 1, mask=vertices < NV, other=0)
    lanes = tl.arange(0, 32)
    degrees = row_end - row_begin
    max_degree = tl.max(degrees, axis=0)

    for edge_offset in range(max_degree):
        edge = row_begin + edge_offset
        active = edge_offset < degrees
        neighbour = tl.load(colidx + edge, mask=active, other=0)
        search_begin = tl.load(rowptr + neighbour, mask=active, other=0)
        search_end = tl.load(rowptr + neighbour + 1, mask=active, other=0)
        counts = tl.full((ROWS, 32), 0, tl.int64)

        for tile_offset in range(0, max_degree, 32):
            offsets = row_begin[:, None] + tile_offset + lanes[None, :]
            valid = active[:, None] & (offsets < row_end[:, None])
            keys = tl.load(colidx + offsets, mask=valid, other=0)
            lo = tl.full((ROWS, 32), 0, tl.int64) + search_begin[:, None]
            hi = tl.full((ROWS, 32), 0, tl.int64) + search_end[:, None] - 1
            hit = tl.full((ROWS, 32), False, tl.int1)

            searching = valid & (lo <= hi)
            while tl.sum(tl.sum(searching.to(tl.int32), axis=1), axis=0) > 0:
                mid = (lo + hi) // 2
                value = tl.load(colidx + mid, mask=searching, other=0)
                hit = hit | (searching & (keys == value))
                lo = tl.where(searching & (keys > value), mid + 1, lo)
                hi = tl.where(searching & (keys < value), mid - 1, hi)
                searching = valid & (lo <= hi) & ~hit

            counts = counts + hit.to(tl.int64)

        tl.store(edge_counts + edge, tl.sum(counts, axis=1), mask=active)


def triangle_count(colidx, esrc, rowptr, total, NE):
    """Count with four vertex-warps per CTA and the baseline's final reduction."""
    NE = int(NE)
    if NE == 0:
        total.zero_()
        return

    vertices = rowptr.numel() - 1
    edge_counts = torch.empty((NE,), device=total.device, dtype=total.dtype)
    rows = 4
    count_intersections[(triton.cdiv(vertices, rows),)](
        colidx, rowptr, edge_counts, NV=vertices, ROWS=rows, num_warps=rows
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
