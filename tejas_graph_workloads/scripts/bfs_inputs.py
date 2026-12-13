# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Convert dense BFS adjacency matrices to unweighted int64 CSR and CSC."""

import numpy as np


def to_csr(graph: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return outgoing row pointers and destination indices, preserving every edge."""
    degrees = np.count_nonzero(graph, axis=1)
    rowptr = np.empty(graph.shape[0] + 1, dtype=np.int64)
    rowptr[0] = 0
    np.cumsum(degrees, out=rowptr[1:])
    colidx = np.empty(int(rowptr[-1]), dtype=np.int64)
    for vertex in range(graph.shape[0]):
        colidx[rowptr[vertex] : rowptr[vertex + 1]] = np.flatnonzero(graph[vertex])
    return rowptr, colidx


def to_csc(graph: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return incoming column pointers and source indices: CSR of the transpose."""
    return to_csr(graph.T)
