# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# Copyright 2015-2019 The Regents of the University of California (GraphBLAST).
# SPDX-License-Identifier: GPL-3.0-or-later

"""Arithmetic and accumulation optimization.

64-bit arithmetic increases register pressure, per-edge output introduces unnecessary
memory traffic, and the fixed search bound limits support for larger graphs. Use 32-bit
internal arithmetic where safe, calculate the required binary-search bound dynamically,
and accumulate a single 64-bit partial count per CTA.
"""

# Source attribution is recorded in the shared baseline.

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..triangle_count_triton_graphblast import sum_counts

NUM_WARPS = 2
LANES_PER_EDGE = 8
EDGES_PER_CTA = NUM_WARPS * 32 // LANES_PER_EDGE


# @triton.autotune(
#     configs=[
#         triton.Config(
#             {"LANES_PER_EDGE": lanes, "EDGES_PER_CTA": warps * 32 // lanes},
#             num_warps=warps,
#         )
#         for warps in (1, 2, 4)
#         for lanes in (8, 16, 32)
#     ],
#     key=["NE", "USE_INT32"],
# )
@triton.jit
def count_intersections(
    colidx,
    esrc,
    rowptr,
    partial_counts,
    NE,
    USE_INT32: tl.constexpr,
    EDGES_PER_CTA: tl.constexpr,
    LANES_PER_EDGE: tl.constexpr,
):
    index_dtype: tl.constexpr = tl.int32 if USE_INT32 else tl.int64
    index_bits: tl.constexpr = 32 if USE_INT32 else 64
    pid = tl.program_id(0)
    edges = pid.to(index_dtype) * EDGES_PER_CTA + tl.arange(0, EDGES_PER_CTA).to(index_dtype)
    valid_edges = edges < NE
    vertex = tl.load(esrc + edges, mask=valid_edges, other=0).to(index_dtype)
    neighbour = tl.load(colidx + edges, mask=valid_edges, other=0).to(index_dtype)
    src_begin = tl.load(rowptr + vertex, mask=valid_edges, other=0).to(index_dtype)
    src_end = tl.load(rowptr + vertex + 1, mask=valid_edges, other=0).to(index_dtype)
    dst_begin = tl.load(rowptr + neighbour, mask=valid_edges, other=0).to(index_dtype)
    dst_end = tl.load(rowptr + neighbour + 1, mask=valid_edges, other=0).to(index_dtype)

    swap = (src_end - src_begin) > (dst_end - dst_begin)
    row_begin = tl.where(swap, dst_begin, src_begin)
    row_end = tl.where(swap, dst_end, src_end)
    search_begin = tl.where(swap, src_begin, dst_begin)
    search_end = tl.where(swap, src_end, dst_end)
    lanes = tl.arange(0, LANES_PER_EDGE).to(index_dtype)
    counts = tl.full((EDGES_PER_CTA, LANES_PER_EDGE), 0, index_dtype)
    max_degree = tl.max(row_end - row_begin, axis=0)
    max_search_degree = tl.max(search_end - search_begin, axis=0)
    search_steps = index_bits - libdevice.clz(max_search_degree)

    for start in range(0, max_degree, LANES_PER_EDGE):
        offsets = row_begin[:, None] + start + lanes[None, :]
        valid = valid_edges[:, None] & (offsets < row_end[:, None])
        keys = tl.load(colidx + offsets, mask=valid, other=0).to(index_dtype)
        lo = tl.full((EDGES_PER_CTA, LANES_PER_EDGE), 0, index_dtype) + search_begin[:, None]
        hi = tl.full((EDGES_PER_CTA, LANES_PER_EDGE), 0, index_dtype) + search_end[:, None] - 1
        hit = tl.full((EDGES_PER_CTA, LANES_PER_EDGE), False, tl.int1)

        searching = valid & (lo <= hi)
        for _ in range(search_steps):
            mid = (lo + hi) // 2
            value = tl.load(colidx + mid, mask=searching, other=0).to(index_dtype)
            hit = hit | (searching & (keys == value))
            lo = tl.where(searching & (keys > value), mid + 1, lo)
            hi = tl.where(searching & (keys < value), mid - 1, hi)
            searching = valid & (lo <= hi) & ~hit

        counts = counts + hit.to(index_dtype)

    # Each edge count fits in index_dtype; widen before accumulating across edges.
    edge_sums = tl.sum(counts, axis=1).to(tl.int64)
    tl.store(partial_counts + pid, tl.sum(edge_sums, axis=0))


def triangle_count(colidx, esrc, rowptr, total, NE):
    """Count with narrow internal arithmetic and one int64 partial per CTA."""
    NE = int(NE)
    if NE == 0:
        total.zero_()
        return

    vertices = rowptr.numel() - 1
    # Leave room for padded lanes and lo + hi when narrowing absolute CSR offsets.
    use_int32 = NE <= (2**31 - 1 - 32) // 2 and vertices <= 2**31 - 1
    num_parts = triton.cdiv(NE, EDGES_PER_CTA)
    partial_counts = torch.empty((num_parts,), device=total.device, dtype=total.dtype)
    count_intersections[(num_parts,)](
        colidx,
        esrc,
        rowptr,
        partial_counts,
        NE,
        USE_INT32=use_int32,
        EDGES_PER_CTA=EDGES_PER_CTA,
        LANES_PER_EDGE=LANES_PER_EDGE,
        num_warps=NUM_WARPS,
    )

    counts = partial_counts
    block = 256
    while num_parts > block:
        parts = triton.cdiv(num_parts, block)
        reduced_counts = torch.empty((parts,), device=total.device, dtype=total.dtype)
        sum_counts[(parts,)](counts, reduced_counts, num_parts, BLOCK=block, num_warps=4)
        counts = reduced_counts
        num_parts = parts
    sum_counts[(1,)](counts, total, num_parts, BLOCK=block, num_warps=4)
