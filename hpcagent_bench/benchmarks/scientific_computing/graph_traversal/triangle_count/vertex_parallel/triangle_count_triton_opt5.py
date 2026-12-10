# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# Copyright 2015-2019 The Regents of the University of California (GraphBLAST).
# SPDX-License-Identifier: GPL-3.0-or-later

"""Intra-vertex subwarp parallelism.

Processing outgoing edges sequentially using an entire warp can lead to poor lane
utilization and repeated instruction overhead. Partition each worker warp into four
eight-lane subwarps to process multiple outgoing edges of the same vertex
simultaneously, preserving independent vertex execution and source metadata reuse.
"""

# Source attribution is recorded in the shared baseline.
# Warp partitions: https://triton-lang.org/main/getting-started/tutorials/gluon/warp-specialization.html

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ..triangle_count_triton_graphblast import sum_counts

LANES_PER_EDGE = 8


@gluon.jit
def count_vertex(colidx, rowptr, edge_counts, vertex, NV: gl.constexpr, LANES_PER_EDGE: gl.constexpr):
    if vertex < NV:
        EDGES_PER_WARP: gl.constexpr = 32 // LANES_PER_EDGE
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [EDGES_PER_WARP, LANES_PER_EDGE], [1, 1], [1, 0])
        edge_layout: gl.constexpr = gl.SliceLayout(1, layout)
        lane_layout: gl.constexpr = gl.SliceLayout(0, layout)
        row_begin = gl.load(rowptr + vertex)
        row_end = gl.load(rowptr + vertex + 1)
        degree = row_end - row_begin
        edge_lanes = gl.arange(0, EDGES_PER_WARP, layout=edge_layout)
        lanes = gl.arange(0, LANES_PER_EDGE, layout=lane_layout)

        for edge_start in range(row_begin, row_end, EDGES_PER_WARP):
            edges = edge_start + edge_lanes
            valid_edges = edges < row_end
            neighbour = gl.load(colidx + edges, mask=valid_edges, other=0)
            neighbour_begin = gl.load(rowptr + neighbour, mask=valid_edges, other=0)
            neighbour_end = gl.load(rowptr + neighbour + 1, mask=valid_edges, other=0)
            swap = degree > (neighbour_end - neighbour_begin)
            probe_begin = gl.where(swap, neighbour_begin, row_begin)
            probe_end = gl.where(swap, neighbour_end, row_end)
            search_begin = gl.where(swap, row_begin, neighbour_begin)
            search_end = gl.where(swap, row_end, neighbour_end)
            counts = gl.full((EDGES_PER_WARP, LANES_PER_EDGE), 0, gl.int64, layout)
            probe_degrees = gl.where(valid_edges, probe_end - probe_begin, 0)
            max_degree = gl.max(probe_degrees, axis=0)

            for start in range(0, max_degree, LANES_PER_EDGE):
                offsets = probe_begin[:, None] + start + lanes[None, :]
                valid = valid_edges[:, None] & (offsets < probe_end[:, None])
                keys = gl.load(colidx + offsets, mask=valid, other=0)
                lo = gl.full((EDGES_PER_WARP, LANES_PER_EDGE), 0, gl.int64, layout) + search_begin[:, None]
                hi = gl.full((EDGES_PER_WARP, LANES_PER_EDGE), 0, gl.int64, layout) + search_end[:, None] - 1
                hit = gl.full((EDGES_PER_WARP, LANES_PER_EDGE), False, gl.int1, layout)

                searching = valid & (lo <= hi)
                for _ in range(6):
                    mid = (lo + hi) // 2
                    value = gl.load(colidx + mid, mask=searching, other=0)
                    hit = hit | (searching & (keys == value))
                    lo = gl.where(searching & (keys > value), mid + 1, lo)
                    hi = gl.where(searching & (keys < value), mid - 1, hi)
                    searching = valid & (lo <= hi) & ~hit

                counts = counts + hit.to(gl.int64)

            gl.store(edge_counts + edges, gl.sum(counts, axis=1), mask=valid_edges)


@gluon.jit
def controller():
    return


# @triton.autotune(
#     configs=[
#         triton.Config({"LANES_PER_EDGE": lanes}, num_warps=4, maxnreg=40)
#         for lanes in (4, 8, 16, 32)
#     ],
#     key=["NV"],
# )
@gluon.jit
def count_intersections(colidx, rowptr, edge_counts, NV: gl.constexpr, LANES_PER_EDGE: gl.constexpr):
    base = gl.program_id(0) * 8
    gl.warp_specialize(
        [
            (controller, ()),
            (count_vertex, (colidx, rowptr, edge_counts, base, NV, LANES_PER_EDGE)),
            (count_vertex, (colidx, rowptr, edge_counts, base + 1, NV, LANES_PER_EDGE)),
            (count_vertex, (colidx, rowptr, edge_counts, base + 2, NV, LANES_PER_EDGE)),
            (count_vertex, (colidx, rowptr, edge_counts, base + 3, NV, LANES_PER_EDGE)),
            (count_vertex, (colidx, rowptr, edge_counts, base + 4, NV, LANES_PER_EDGE)),
            (count_vertex, (colidx, rowptr, edge_counts, base + 5, NV, LANES_PER_EDGE)),
            (count_vertex, (colidx, rowptr, edge_counts, base + 6, NV, LANES_PER_EDGE)),
            (count_vertex, (colidx, rowptr, edge_counts, base + 7, NV, LANES_PER_EDGE)),
        ],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [40, 40, 40, 40, 40, 40, 40, 40],
    )


def triangle_count(colidx, esrc, rowptr, total, NE):
    """Count using independent vertex-warps and intra-vertex subwarps."""
    NE = int(NE)
    if NE == 0:
        total.zero_()
        return

    vertices = rowptr.numel() - 1
    edge_counts = torch.empty((NE,), device=total.device, dtype=total.dtype)
    count_intersections[(triton.cdiv(vertices, 8),)](
        colidx,
        rowptr,
        edge_counts,
        NV=vertices,
        LANES_PER_EDGE=LANES_PER_EDGE,
        num_warps=4,
        maxnreg=40,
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
