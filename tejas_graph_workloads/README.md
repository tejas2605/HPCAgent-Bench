# Graph workload experiments

Prepare `.venv` once using the [student-cluster guide](../docs/student_cluster_triton.md).
Run from the repository root:

```bash
srun --gpus 5060ti:1 --pty -A dphpc -t 30 bash --login

for version in edge_parallel/final vertex_parallel/final; do
    bash tejas_graph_workloads/scripts/check_triangle_count.sh M "$version"
    bash tejas_graph_workloads/scripts/benchmark_graph.sh triangle_count L "$version" 30
    bash tejas_graph_workloads/scripts/profile_graph.sh triangle_count L "$version"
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

Generate the paper figures from saved results (no GPU needed):

```bash
python tejas_graph_workloads/plots/plot_triangle_count.py
```

`plots/` receives vector PDFs, 400 dpi PNGs and the CSV behind each plot
(`triangle_count_progression` and `triangle_count_workload_variation`). The progression
uses historical L/seed-0 comparisons (one warmup, 30 calls) with 95% timing-bootstrap
intervals. Its work-mapping stage compares edge Opt1 with vertex Opt2 (Gluon).
The final bars use geometric means across five seeds per workload (five warmups,
30 calls), with whiskers showing the seed minimum and maximum. These are ranges,
not confidence intervals: five seeds fall below the repository's minimum-sample
rule for confidence intervals. Progression CIs use black capped whiskers drawn
over the markers so narrow intervals remain visible. Both axes use log2 ratios
labelled as speedups; the bar axis starts at 1.5x. These are different experiments; their final points need
not coincide. Plotting reuses the shared palette, style, statistics and PDF/PNG export.
The small L timing-text inputs are included with the artifacts so these figures
can be regenerated after checkout; full profiler reports remain local.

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

Check the sparse BFS baselines on the same generated graph against NumPy:

```bash
bash tejas_graph_workloads/scripts/check_bfs.sh M both
```

Use `push` or `pull` to check one baseline, and an optional third argument for the
seed. `scripts/bfs_inputs.py` builds outgoing CSR and incoming CSC on the CPU.
Each baseline is checked three times with fresh levels. Checks print only;
the original BFS input generator, references and YAML remain unchanged.

Save BFS baseline timings on L:

```bash
for direction in push pull; do
    bash tejas_graph_workloads/scripts/benchmark_graph.sh bfs L "$direction/baseline" 30
done
```

Each command validates and saves the median and 30 complete-call GPU-event
timings after five warmups to `results/bfs/{push,pull}/time_L_baseline.txt`.
Graph generation, conversion, transfers and level resets are outside timing.

Profile separately:

```bash
for direction in push pull; do
    bash tejas_graph_workloads/scripts/profile_graph.sh bfs L "$direction/baseline"
done
```

Profiling validates and captures one traversal after one warmup, saving the
Nsight report, `details.txt` and `metadata.txt` in
`results/bfs/{push,pull}/profile_L_baseline/`. It does not run timing benchmarks.
Nonzero seeds add `_seedN` after the preset, as for triangle count.
The previous triangle-count script names remain supported.

Compare each sparse baseline with the original dense `bfs_triton.py` (`init`):

```bash
for direction in push pull; do
    bash tejas_graph_workloads/scripts/benchmark_graph.sh bfs L "$direction/baseline" 30 --compare-init
done
```

Each pair uses the same graph, five warmups per version and 30 calls per version,
alternating timing order. Both outputs are validated against NumPy. Medians,
speedup (`init time / baseline time`) and samples are saved to
`results/bfs/{push,pull}/compare_L_baseline_vs_init.txt`. Conversion is excluded,
so this comparison includes the effect of dense versus sparse storage.

Push opt1 compacts the frontier and launches one warp per active vertex:

```bash
bash tejas_graph_workloads/scripts/check_bfs.sh M push/opt1
bash tejas_graph_workloads/scripts/benchmark_graph.sh bfs L push/opt1 30
bash tejas_graph_workloads/scripts/profile_graph.sh bfs L push/opt1
```

The benchmark compares opt1 against the current push baseline over 30 calls,
saving `results/bfs/push/compare_L_opt1.txt`. The separate profiling command
saves its results in `results/bfs/push/profile_L_opt1/`.

Push opt2 distributes each active vertex's adjacency tiles across multiple CTAs.
Autotuning is commented out. The L, seed 0 winners are pinned as
`(TILE, SPLIT, num_warps) = (128, 16, 4)` for frontiers below 128 vertices and
`(128, 1, 4)` otherwise. The threshold itself was not tuned.

```bash
bash tejas_graph_workloads/scripts/check_bfs.sh L push/opt2
bash tejas_graph_workloads/scripts/benchmark_graph.sh bfs L push/opt2 30
bash tejas_graph_workloads/scripts/profile_graph.sh bfs L push/opt2
```

Results go to `results/bfs/push/compare_L_opt2.txt` and `profile_L_opt2/`.

Push opt3 uses relaxed GPU-scoped atomic OR with opt2's pinned configurations:

```bash
bash tejas_graph_workloads/scripts/check_bfs.sh M push/opt3
bash tejas_graph_workloads/scripts/benchmark_graph.sh bfs XL push/opt3 30
bash tejas_graph_workloads/scripts/profile_graph.sh bfs XL push/opt3
```

Results go to `results/bfs/push/compare_XL_opt3.txt` and `profile_XL_opt3/`.

Pull opt1 stops after the first 32-entry incoming-neighbour tile containing a
frontier vertex, with the baseline's mapping and traversal control unchanged:

```bash
bash tejas_graph_workloads/scripts/check_bfs.sh M pull/opt1
bash tejas_graph_workloads/scripts/benchmark_graph.sh bfs XL pull/opt1 30
bash tejas_graph_workloads/scripts/profile_graph.sh bfs XL pull/opt1
```

Results go to `results/bfs/pull/compare_XL_opt1.txt` and `profile_XL_opt1/`.

Pull opt2 retains opt1 for frontiers smaller than `N/32`. For larger frontiers,
the XL, seed 0 tuning winner is pinned: eight lanes per destination, eight
destinations per CTA and two warps. Autotuning is commented out.

```bash
bash tejas_graph_workloads/scripts/check_bfs.sh XL pull/opt2
bash tejas_graph_workloads/scripts/benchmark_graph.sh bfs XL pull/opt2 30
bash tejas_graph_workloads/scripts/profile_graph.sh bfs XL pull/opt2
```

Results go to `results/bfs/pull/compare_XL_opt2.txt` and `profile_XL_opt2/`.

Hybrid BFS combines push opt3 and pull opt2 with frontier-size direction
selection. Compare it with both push and pull baselines on the same graph:

```bash
bash tejas_graph_workloads/scripts/check_bfs.sh M hybrid/final
bash tejas_graph_workloads/scripts/benchmark_graph.sh bfs XL hybrid/final 30
bash tejas_graph_workloads/scripts/profile_graph.sh bfs XL hybrid/final
```

The comparison uses five warmups and 30 timings per version, rotating their order
and validating every timed output. CSR/CSC construction and transfers precede
timing; internal allocations, level updates and compaction are included.
Results go to `results/bfs/hybrid/compare_XL_final.txt` and `profile_XL_final/`.
