# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# Copyright 2015-2019 The Regents of the University of California (GraphBLAST).
# SPDX-License-Identifier: GPL-3.0-or-later

"""Subwarp parallelism.

Assigning an entire warp to an intersection underutilizes lanes when adjacency lists are
short. Partition each warp into four eight-lane subwarps, processing multiple edge
intersections simultaneously to improve lane utilization and amortize instruction
overhead.
"""

# Source attribution is recorded in the shared baseline.

import torch
import triton
import triton.language as tl

from ..triangle_count_triton_graphblast import sum_counts


# @triton.autotune(
#     configs=[
#         triton.Config(
#             {"LANES_PER_EDGE": lanes, "EDGES_PER_CTA": warps * 32 // lanes},
#             num_warps=warps,
#         )
#         for warps in (1, 2, 4)
#         for lanes in (8, 16, 32)
#     ],
#     key=["NE"],
# )
@triton.jit
def count_intersections(
    colidx, esrc, rowptr, edge_counts, NE, EDGES_PER_CTA: tl.constexpr, LANES_PER_EDGE: tl.constexpr
):
    edges = tl.program_id(0) * EDGES_PER_CTA + tl.arange(0, EDGES_PER_CTA)
    valid_edges = edges < NE
    vertex = tl.load(esrc + edges, mask=valid_edges, other=0)
    neighbour = tl.load(colidx + edges, mask=valid_edges, other=0)
    src_begin = tl.load(rowptr + vertex, mask=valid_edges, other=0)
    src_end = tl.load(rowptr + vertex + 1, mask=valid_edges, other=0)
    dst_begin = tl.load(rowptr + neighbour, mask=valid_edges, other=0)
    dst_end = tl.load(rowptr + neighbour + 1, mask=valid_edges, other=0)

    # Probe the shorter list and binary-search the longer list.
    swap = (src_end - src_begin) > (dst_end - dst_begin)
    row_begin = tl.where(swap, dst_begin, src_begin)
    row_end = tl.where(swap, dst_end, src_end)
    search_begin = tl.where(swap, src_begin, dst_begin)
    search_end = tl.where(swap, src_end, dst_end)
    lanes = tl.arange(0, LANES_PER_EDGE)
    counts = tl.full((EDGES_PER_CTA, LANES_PER_EDGE), 0, tl.int64)
    max_degree = tl.max(row_end - row_begin, axis=0)

    for start in range(0, max_degree, LANES_PER_EDGE):
        offsets = row_begin[:, None] + start + lanes[None, :]
        valid = valid_edges[:, None] & (offsets < row_end[:, None])
        keys = tl.load(colidx + offsets, mask=valid, other=0)
        lo = tl.full((EDGES_PER_CTA, LANES_PER_EDGE), 0, tl.int64) + search_begin[:, None]
        hi = tl.full((EDGES_PER_CTA, LANES_PER_EDGE), 0, tl.int64) + search_end[:, None] - 1
        hit = tl.full((EDGES_PER_CTA, LANES_PER_EDGE), False, tl.int1)

        searching = valid & (lo <= hi)
        for _ in range(6):
            mid = (lo + hi) // 2
            value = tl.load(colidx + mid, mask=searching, other=0)
            hit = hit | (searching & (keys == value))
            lo = tl.where(searching & (keys > value), mid + 1, lo)
            hi = tl.where(searching & (keys < value), mid - 1, hi)
            searching = valid & (lo <= hi) & ~hit

        counts = counts + hit.to(tl.int64)

    tl.store(edge_counts + edges, tl.sum(counts, axis=1), mask=valid_edges)


def triangle_count(colidx, esrc, rowptr, total, NE):
    """Count using subwarp parallelism and shorter-list probing."""
    NE = int(NE)
    if NE == 0:
        total.zero_()
        return

    edge_counts = torch.empty((NE,), device=total.device, dtype=total.dtype)
    num_warps = 2
    lanes_per_edge = 8
    edges_per_cta = num_warps * 32 // lanes_per_edge
    count_intersections[(triton.cdiv(NE, edges_per_cta),)](
        colidx,
        esrc,
        rowptr,
        edge_counts,
        NE,
        EDGES_PER_CTA=edges_per_cta,
        LANES_PER_EDGE=lanes_per_edge,
        num_warps=num_warps,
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
