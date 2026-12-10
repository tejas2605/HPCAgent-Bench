# Triangle-count experiments

Prepare `.venv` once using the [student-cluster guide](../docs/student_cluster_triton.md).
Run from the repository root:

```bash
srun --gpus 5060ti:1 --pty -A dphpc -t 30 bash --login

for version in edge_parallel/final vertex_parallel/final; do
    bash tejas_graph_workloads/scripts/check_triangle_count.sh M "$version"
    bash tejas_graph_workloads/scripts/compare_triangle_count.sh L "$version" 30
    bash tejas_graph_workloads/scripts/profile_triangle_count.sh L "$version"
done
```

Scripts set up the environment automatically. Checks print to the terminal only.
Comparisons validate both versions and save medians, speedup, and 30 timing samples
per version. Profiling saves the Nsight report, `details.txt`, and `metadata.txt`.

For the final baseline/edge/vertex comparison on L and XL, seeds 0–4:

```bash
bash tejas_graph_workloads/scripts/compare_final_triangle_count.sh
```

This fills `results/triangle_count/compare_L_XL_seeds0-4.csv`, whose graph statistics
are already populated. Each row is validated against the compiled reference, using
one shared graph, five warmup calls and 30 CUDA-event timing repetitions per version.
Timing covers the complete call, including internal allocations and reductions;
generation, preprocessing, transfers and compilation are excluded. Only baseline
time is stored; final versions report speedups, plus `vertex_to_edge_ratio`
(`vertex time / edge time`).
The work estimate is `min(d_u, d_v) * ceil(log2(max(d_u, d_v) + 1))` per edge,
summed over outgoing edges for each vertex. Shorter-list percentiles are taken
across all edges; CV uses population standard deviation divided by the mean.
The CSV retains graph size, outgoing-degree statistics, shorter-list mean/p95,
estimated edge-work mean, edge/vertex work CVs, and performance results.
Decimal values are rounded to three places; GPU/setup metadata is omitted.

Select any version below, or use `baseline` or `init`. Every comparison uses the
shared GraphBLAST-derived baseline.

| Version | Edge parallel | Vertex parallel |
| --- | --- | --- |
| `opt1` | One warp per edge | Four vertices per CTA, ordinary Triton |
| `opt2` | Fixed search iterations | Independent Gluon workers |
| `opt3` | Shorter-list probing | Fixed search iterations |
| `opt4` | Subwarps | Shorter-list probing |
| `opt5` | — | Intra-vertex subwarps |
| `final` | Narrow arithmetic, calculated bounds, CTA counts | Narrow arithmetic, calculated bounds, vertex counts |

For example, use `edge_parallel/opt3` or `vertex_parallel/opt4`.
Both final versions use eight lanes per edge, with autotuning disabled.
Versions with six fixed search iterations require searched lists of at most 63 entries.

Results use the same family folders as the implementations:

```text
results/triangle_count/
    profile_L_baseline/
    compare_L_init.txt
    edge_parallel/compare_L_final.txt
    edge_parallel/profile_L_final/
    vertex_parallel/compare_L_final.txt
    vertex_parallel/profile_L_final/
```

The default input seed is zero. Override it with
`HPCAGENT_BENCH_SEEDS_INPUT_DIST=1 bash ...`; nonzero-seed results include
`_seed1` in their names. Rerunning the same preset, version, and seed overwrites
its results. Existing results were renamed to match the new numbering; saved
measurements and raw Nsight reports are unchanged.
