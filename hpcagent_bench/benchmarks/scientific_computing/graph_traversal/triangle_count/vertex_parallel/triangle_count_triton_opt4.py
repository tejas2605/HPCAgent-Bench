# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# Copyright 2015-2019 The Regents of the University of California (GraphBLAST).
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shorter-list probing.

Probing the source adjacency list regardless of its size can introduce unnecessary
intersection work. Probe the shorter adjacency list and binary-search the longer one to
reduce the number of candidate keys while retaining vertex-level work assignment.
"""

# Source attribution is recorded in the shared baseline.
# Warp partitions: https://triton-lang.org/main/getting-started/tutorials/gluon/warp-specialization.html

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ..triangle_count_triton_graphblast import sum_counts


@gluon.jit
def count_vertex(colidx, rowptr, edge_counts, vertex, NV: gl.constexpr):
    if vertex < NV:
        layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
        row_begin = gl.load(rowptr + vertex)
        row_end = gl.load(rowptr + vertex + 1)
        lanes = gl.arange(0, 32, layout=layout)

        for edge in range(row_begin, row_end):
            neighbour = gl.load(colidx + edge)
            neighbour_begin = gl.load(rowptr + neighbour)
            neighbour_end = gl.load(rowptr + neighbour + 1)
            swap = (row_end - row_begin) > (neighbour_end - neighbour_begin)
            probe_begin = gl.where(swap, neighbour_begin, row_begin)
            probe_end = gl.where(swap, neighbour_end, row_end)
            search_begin = gl.where(swap, row_begin, neighbour_begin)
            search_end = gl.where(swap, row_end, neighbour_end)
            counts = gl.full((32,), 0, gl.int64, layout)

            for start in range(probe_begin, probe_end, 32):
                offsets = start + lanes
                valid = offsets < probe_end
                keys = gl.load(colidx + offsets, mask=valid, other=0)
                lo = gl.full((32,), 0, gl.int64, layout) + search_begin
                hi = gl.full((32,), 0, gl.int64, layout) + search_end - 1
                hit = gl.full((32,), False, gl.int1, layout)

                searching = valid & (lo <= hi)
                for _ in range(6):
                    mid = (lo + hi) // 2
                    value = gl.load(colidx + mid, mask=searching, other=0)
                    hit = hit | (searching & (keys == value))
                    lo = gl.where(searching & (keys > value), mid + 1, lo)
                    hi = gl.where(searching & (keys < value), mid - 1, hi)
                    searching = valid & (lo <= hi) & ~hit

                counts = counts + hit.to(gl.int64)

            gl.store(edge_counts + edge, gl.sum(counts, axis=0))


@gluon.jit
def controller():
    return


@gluon.jit
def count_intersections(colidx, rowptr, edge_counts, NV: gl.constexpr):
    base = gl.program_id(0) * 8
    gl.warp_specialize(
        [
            (controller, ()),
            (count_vertex, (colidx, rowptr, edge_counts, base, NV)),
            (count_vertex, (colidx, rowptr, edge_counts, base + 1, NV)),
            (count_vertex, (colidx, rowptr, edge_counts, base + 2, NV)),
            (count_vertex, (colidx, rowptr, edge_counts, base + 3, NV)),
            (count_vertex, (colidx, rowptr, edge_counts, base + 4, NV)),
            (count_vertex, (colidx, rowptr, edge_counts, base + 5, NV)),
            (count_vertex, (colidx, rowptr, edge_counts, base + 6, NV)),
            (count_vertex, (colidx, rowptr, edge_counts, base + 7, NV)),
        ],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [40, 40, 40, 40, 40, 40, 40, 40],
    )


def triangle_count(colidx, esrc, rowptr, total, NE):
    """Count with independent one-warp workers and the baseline's reduction."""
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
