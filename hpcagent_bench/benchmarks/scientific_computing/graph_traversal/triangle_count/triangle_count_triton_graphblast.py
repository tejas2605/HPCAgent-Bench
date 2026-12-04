# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# Copyright 2015-2019 The Regents of the University of California (GraphBLAST).
# SPDX-License-Identifier: GPL-3.0-or-later

"""GraphBLAST-derived triangle counting on degree-oriented CSR graphs.

Computes B<F> = F @ F.T, then sums B. One program with one warp handles each
row, processing its edges sequentially. Lanes binary-search the source row's
neighbours in the destination row and write one intersection count per edge.

Source: GraphBLAST (Apache-2.0), commit f56f9677276c574c6fe4f1cc104d51f13717e165,
graphblas/algorithm/tc.hpp and graphblas/backend/cuda/kernels/spgemm.hpp.
https://github.com/gunrock/graphblast

Adaptations: retain the benchmark's degree orientation and int64 arrays, treat
adjacency values as implicit ones, and replace CUB's reduction with Triton.
The final count stays on the GPU in total. No GraphBLAST runtime is required.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def count_intersections(colidx, rowptr, edge_counts):
    vertex = tl.program_id(0)
    row_begin = tl.load(rowptr + vertex)
    row_end = tl.load(rowptr + vertex + 1)
    lanes = tl.arange(0, 32)

    for edge in range(row_begin, row_end):
        neighbour = tl.load(colidx + edge)
        search_begin = tl.load(rowptr + neighbour)
        search_end = tl.load(rowptr + neighbour + 1)
        counts = tl.full((32,), 0, tl.int64)

        for start in range(row_begin, row_end, 32):
            offsets = start + lanes
            valid = offsets < row_end
            keys = tl.load(colidx + offsets, mask=valid, other=0)
            lo = tl.full((32,), 0, tl.int64) + search_begin
            hi = tl.full((32,), 0, tl.int64) + search_end - 1
            hit = tl.full((32,), False, tl.int1)

            searching = valid & (lo <= hi)
            while tl.sum(searching.to(tl.int32), axis=0) > 0:
                mid = (lo + hi) // 2
                value = tl.load(colidx + mid, mask=searching, other=0)
                hit = hit | (searching & (keys == value))
                lo = tl.where(searching & (keys > value), mid + 1, lo)
                hi = tl.where(searching & (keys < value), mid - 1, hi)
                searching = valid & (lo <= hi) & ~hit

            counts = counts + hit.to(tl.int64)

        tl.store(edge_counts + edge, tl.sum(counts, axis=0))


@triton.jit
def sum_counts(counts, sums, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(counts + offsets, mask=offsets < N, other=0)
    tl.store(sums + tl.program_id(0), tl.sum(values, axis=0))


def triangle_count(colidx, esrc, rowptr, total, NE):
    """Overwrite total with the triangle count; esrc is retained for ABI compatibility."""
    NE = int(NE)
    if NE == 0:
        total.zero_()
        return

    vertices = rowptr.numel() - 1
    edge_counts = torch.empty((NE,), device=total.device, dtype=total.dtype)
    count_intersections[(vertices,)](colidx, rowptr, edge_counts, num_warps=1)

    # Reduce the materialized edge counts in blocks, then write the final sum.
    counts = edge_counts
    block = 256
    while NE > block:
        parts = triton.cdiv(NE, block)
        partial_counts = torch.empty((parts,), device=total.device, dtype=total.dtype)
        sum_counts[(parts,)](counts, partial_counts, NE, BLOCK=block, num_warps=4)
        counts = partial_counts
        NE = parts
    sum_counts[(1,)](counts, total, NE, BLOCK=block, num_warps=4)
