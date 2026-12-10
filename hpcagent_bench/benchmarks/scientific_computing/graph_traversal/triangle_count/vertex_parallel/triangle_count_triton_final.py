# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# Copyright 2015-2019 The Regents of the University of California (GraphBLAST).
# SPDX-License-Identifier: GPL-3.0-or-later

"""Arithmetic and accumulation optimization.

Processing multiple intersections per warp increases register pressure and can introduce
register spilling, while storing individual edge counts creates unnecessary memory
traffic. Use 32-bit internal arithmetic where safe, generalize the binary-search bound
based on adjacency-list lengths, and accumulate a single 64-bit count per vertex before
writing to global memory.
"""

# Source attribution is recorded in the shared baseline.
# Warp partitions: https://triton-lang.org/main/getting-started/tutorials/gluon/warp-specialization.html

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.extra import libdevice

from ..triangle_count_triton_graphblast import sum_counts

LANES_PER_EDGE = 8


@gluon.jit
def count_vertex(
    colidx, rowptr, vertex_counts, vertex, NV: gl.constexpr, USE_INT32: gl.constexpr, LANES_PER_EDGE: gl.constexpr
):
    if vertex < NV:
        index_dtype: gl.constexpr = gl.int32 if USE_INT32 else gl.int64
        index_bits: gl.constexpr = 32 if USE_INT32 else 64
        EDGES_PER_WARP: gl.constexpr = 32 // LANES_PER_EDGE
        layout: gl.constexpr = gl.BlockedLayout([1, 1], [EDGES_PER_WARP, LANES_PER_EDGE], [1, 1], [1, 0])
        edge_layout: gl.constexpr = gl.SliceLayout(1, layout)
        lane_layout: gl.constexpr = gl.SliceLayout(0, layout)
        row_begin = gl.load(rowptr + vertex).to(index_dtype)
        row_end = gl.load(rowptr + vertex + 1).to(index_dtype)
        degree = row_end - row_begin
        edge_lanes = gl.arange(0, EDGES_PER_WARP, layout=edge_layout).to(index_dtype)
        lanes = gl.arange(0, LANES_PER_EDGE, layout=lane_layout).to(index_dtype)
        vertex_count = gl.full((), 0, gl.int64)

        for edge_start in range(row_begin, row_end, EDGES_PER_WARP):
            edges = edge_start + edge_lanes
            valid_edges = edges < row_end
            neighbour = gl.load(colidx + edges, mask=valid_edges, other=0).to(index_dtype)
            neighbour_begin = gl.load(rowptr + neighbour, mask=valid_edges, other=0).to(index_dtype)
            neighbour_end = gl.load(rowptr + neighbour + 1, mask=valid_edges, other=0).to(index_dtype)
            swap = degree > (neighbour_end - neighbour_begin)
            probe_begin = gl.where(swap, neighbour_begin, row_begin)
            probe_end = gl.where(swap, neighbour_end, row_end)
            search_begin = gl.where(swap, row_begin, neighbour_begin)
            search_end = gl.where(swap, row_end, neighbour_end)
            counts = gl.full((EDGES_PER_WARP, LANES_PER_EDGE), 0, index_dtype, layout)
            probe_degrees = gl.where(valid_edges, probe_end - probe_begin, 0)
            max_degree = gl.max(probe_degrees, axis=0)
            search_degrees = gl.where(valid_edges, search_end - search_begin, 0)
            max_search_degree = gl.max(search_degrees, axis=0)
            search_steps = index_bits - libdevice.clz(max_search_degree)

            for start in range(0, max_degree, LANES_PER_EDGE):
                offsets = probe_begin[:, None] + start + lanes[None, :]
                valid = valid_edges[:, None] & (offsets < probe_end[:, None])
                keys = gl.load(colidx + offsets, mask=valid, other=0).to(index_dtype)
                lo = gl.full((EDGES_PER_WARP, LANES_PER_EDGE), 0, index_dtype, layout) + search_begin[:, None]
                hi = gl.full((EDGES_PER_WARP, LANES_PER_EDGE), 0, index_dtype, layout) + search_end[:, None] - 1
                hit = gl.full((EDGES_PER_WARP, LANES_PER_EDGE), False, gl.int1, layout)

                searching = valid & (lo <= hi)
                for _ in range(search_steps):
                    mid = (lo + hi) // 2
                    value = gl.load(colidx + mid, mask=searching, other=0).to(index_dtype)
                    hit = hit | (searching & (keys == value))
                    lo = gl.where(searching & (keys > value), mid + 1, lo)
                    hi = gl.where(searching & (keys < value), mid - 1, hi)
                    searching = valid & (lo <= hi) & ~hit

                counts = counts + hit.to(index_dtype)

            # Widen each edge count before accumulating across edges and batches.
            edge_sums = gl.sum(counts, axis=1).to(gl.int64)
            vertex_count = vertex_count + gl.sum(edge_sums, axis=0)

        gl.store(vertex_counts + vertex, vertex_count)


@gluon.jit
def controller():
    return


# @triton.autotune(
#     configs=[triton.Config({"LANES_PER_EDGE": lanes}, num_warps=4, maxnreg=40) for lanes in (4, 8, 16, 32)],
#     key=["NV", "USE_INT32"],
# )
@gluon.jit
def count_intersections(
    colidx, rowptr, vertex_counts, NV: gl.constexpr, USE_INT32: gl.constexpr, LANES_PER_EDGE: gl.constexpr
):
    index_dtype: gl.constexpr = gl.int32 if USE_INT32 else gl.int64
    base = gl.program_id(0).to(index_dtype) * 8
    gl.warp_specialize(
        [
            (controller, ()),
            (count_vertex, (colidx, rowptr, vertex_counts, base, NV, USE_INT32, LANES_PER_EDGE)),
            (count_vertex, (colidx, rowptr, vertex_counts, base + 1, NV, USE_INT32, LANES_PER_EDGE)),
            (count_vertex, (colidx, rowptr, vertex_counts, base + 2, NV, USE_INT32, LANES_PER_EDGE)),
            (count_vertex, (colidx, rowptr, vertex_counts, base + 3, NV, USE_INT32, LANES_PER_EDGE)),
            (count_vertex, (colidx, rowptr, vertex_counts, base + 4, NV, USE_INT32, LANES_PER_EDGE)),
            (count_vertex, (colidx, rowptr, vertex_counts, base + 5, NV, USE_INT32, LANES_PER_EDGE)),
            (count_vertex, (colidx, rowptr, vertex_counts, base + 6, NV, USE_INT32, LANES_PER_EDGE)),
            (count_vertex, (colidx, rowptr, vertex_counts, base + 7, NV, USE_INT32, LANES_PER_EDGE)),
        ],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [40, 40, 40, 40, 40, 40, 40, 40],
    )


def triangle_count(colidx, esrc, rowptr, total, NE):
    """Count with narrow internal arithmetic and one int64 partial per vertex."""
    NE = int(NE)
    if NE == 0:
        total.zero_()
        return

    vertices = rowptr.numel() - 1
    # Leave room for padded indices and lo + hi when narrowing absolute CSR offsets.
    use_int32 = NE <= (2**31 - 1 - 32) // 2 and vertices <= 2**31 - 1 - 8
    vertex_counts = torch.empty((vertices,), device=total.device, dtype=total.dtype)
    count_intersections[(triton.cdiv(vertices, 8),)](
        colidx,
        rowptr,
        vertex_counts,
        NV=vertices,
        USE_INT32=use_int32,
        LANES_PER_EDGE=LANES_PER_EDGE,
        num_warps=4,
        maxnreg=40,
    )

    counts = vertex_counts
    block = 256
    while vertices > block:
        parts = triton.cdiv(vertices, block)
        partial_counts = torch.empty((parts,), device=total.device, dtype=total.dtype)
        sum_counts[(parts,)](counts, partial_counts, vertices, BLOCK=block, num_warps=4)
        counts = partial_counts
        vertices = parts
    sum_counts[(1,)](counts, total, vertices, BLOCK=block, num_warps=4)
