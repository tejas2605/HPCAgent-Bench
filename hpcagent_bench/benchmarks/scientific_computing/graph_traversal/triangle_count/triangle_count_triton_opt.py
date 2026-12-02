# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Triangle counting with two cooperating lanes per edge.

Each program handles 64 edges, splitting each shorter neighbour list across two
lanes. Search methods and integer precision follow opt2. Block counts are reduced
in a second launch.
"""

import torch
import triton
import triton.language as tl


# Number of samples in the reference's first search phase.
WARP_SIZE = tl.constexpr(32)


@triton.jit
def _count_triangles(
    colidx, esrc, rowptr, partial_counts,
    NE: tl.constexpr, EDGES_PER_BLOCK: tl.constexpr, LANES_PER_EDGE: tl.constexpr,
):
    edges = tl.program_id(0) * EDGES_PER_BLOCK + tl.arange(0, EDGES_PER_BLOCK)
    valid = edges < NE
    v = tl.load(esrc + edges, mask=valid, other=0)
    u = tl.load(colidx + edges, mask=valid, other=0)
    v_begin = tl.load(rowptr + v, mask=valid, other=0)
    v_end = tl.load(rowptr + v + 1, mask=valid, other=0)
    u_begin = tl.load(rowptr + u, mask=valid, other=0)
    u_end = tl.load(rowptr + u + 1, mask=valid, other=0)
    v_size = v_end - v_begin
    u_size = u_end - u_begin

    swap = v_size > u_size
    lookup_begin = tl.where(swap, u_begin, v_begin)
    lookup_size = tl.where(swap, u_size, v_size)
    search_begin = tl.where(swap, v_begin, u_begin)
    search_size = tl.where(swap, v_size, u_size)
    lookup_size = tl.where(valid & (search_size > 0), lookup_size, 0)
    short_lists = tl.max(search_size, axis=0) <= 63
    max_lookup = tl.max(lookup_size, axis=0)

    # Rows represent edges; columns split that edge's keys across cooperating lanes.
    valid = valid[:, None]
    lookup_begin = lookup_begin[:, None]
    lookup_size = lookup_size[:, None]
    search_begin = search_begin[:, None]
    search_size = search_size[:, None]
    lanes = tl.arange(0, LANES_PER_EDGE)[None, :]
    counts = tl.full((EDGES_PER_BLOCK, LANES_PER_EDGE), 0, tl.int64)

    for start in range(0, max_lookup, LANES_PER_EDGE):
        index = start + lanes
        active = valid & (index < lookup_size)
        key = tl.load(colidx + lookup_begin + index, mask=active, other=0)
        hit = tl.full((EDGES_PER_BLOCK, LANES_PER_EDGE), False, tl.int1)
        if short_lists:
            # Local bounds fit in int32 because every search list has at most 63 elements.
            short_lo = tl.full((EDGES_PER_BLOCK, LANES_PER_EDGE), 0, tl.int32)
            short_hi = tl.broadcast_to(
                search_size.to(tl.int32) - 1, (EDGES_PER_BLOCK, LANES_PER_EDGE)
            )
            for _ in range(6):
                searching = active & (short_hi >= short_lo) & ~hit
                short_mid = (short_lo + short_hi) // 2
                value = tl.load(colidx + search_begin + short_mid, mask=searching, other=0)
                hit = hit | (searching & (key == value))
                short_hi = tl.where(searching & (key < value), short_mid - 1, short_hi)
                short_lo = tl.where(searching & (key > value), short_mid + 1, short_lo)
        else:
            bottom = tl.full((EDGES_PER_BLOCK, LANES_PER_EDGE), 0, tl.int64)
            top = tl.full((EDGES_PER_BLOCK, LANES_PER_EDGE), WARP_SIZE, tl.int64)

            # Keep opt1's search for blocks containing longer lists.
            searching = active & (top > bottom + 1) & ~hit
            for _ in range(5):
                mid = (top + bottom) // 2
                sample = search_begin + mid * search_size // WARP_SIZE
                value = tl.load(colidx + sample, mask=searching, other=0)
                hit = hit | (searching & (key == value))
                top = tl.where(searching & (key < value), mid, top)
                bottom = tl.where(searching & (key > value), mid, bottom)
                searching = active & (top > bottom + 1) & ~hit

            lo = bottom * search_size // WARP_SIZE
            hi = top * search_size // WARP_SIZE - 1
            searching = active & (hi >= lo) & ~hit
            while tl.sum(tl.sum(searching.to(tl.int32), axis=1), axis=0) > 0:
                mid = (lo + hi) // 2
                value = tl.load(colidx + search_begin + mid, mask=searching, other=0)
                hit = hit | (searching & (key == value))
                hi = tl.where(searching & (key < value), mid - 1, hi)
                lo = tl.where(searching & (key > value), mid + 1, lo)
                searching = active & (hi >= lo) & ~hit

        counts = counts + hit.to(tl.int64)

    edge_counts = tl.sum(counts, axis=1)
    tl.store(partial_counts + tl.program_id(0), tl.sum(edge_counts, axis=0))


@triton.jit
def _sum_counts(partial_counts, total, PARTS: tl.constexpr, BLOCK: tl.constexpr):
    lanes = tl.arange(0, BLOCK)
    accumulated = tl.full((BLOCK,), 0, tl.int64)
    for start in range(0, PARTS, BLOCK):
        offsets = start + lanes
        values = tl.load(partial_counts + offsets, mask=offsets < PARTS, other=0)
        accumulated = accumulated + values
    tl.store(total, tl.sum(accumulated, axis=0))


def triangle_count(colidx, esrc, rowptr, total, NE):
    """Overwrite total with the triangle count of the supplied oriented graph."""
    NE = int(NE)
    lanes_per_edge = 2
    edges_per_block = 128 // lanes_per_edge
    parts = triton.cdiv(NE, edges_per_block)
    partial_counts = torch.empty((parts,), device=total.device, dtype=total.dtype)
    _count_triangles[(parts,)](
        colidx, esrc, rowptr, partial_counts, NE,
        EDGES_PER_BLOCK=edges_per_block, LANES_PER_EDGE=lanes_per_edge, num_warps=4,
    )
    _sum_counts[(1,)](partial_counts, total, parts, BLOCK=256, num_warps=4)
