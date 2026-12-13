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

Save BFS baseline timings and profile each direction on L:

```bash
for direction in push pull; do
    bash tejas_graph_workloads/scripts/profile_graph.sh bfs L "$direction/baseline"
done
```

Each command first validates and saves the median and 30 complete-call GPU-event
timings after five warmups, then profiles one traversal after a separate warmup.
Graph generation, conversion, transfers and level resets are outside timing.
Results go to `results/bfs/{push,pull}/time_L_baseline.txt` and
`results/bfs/{push,pull}/profile_L_baseline/{bfs.ncu-rep,details.txt,metadata.txt}`.
Nonzero seeds add `_seedN` after the preset, as for triangle count.

For timing only, run `bash tejas_graph_workloads/scripts/benchmark_graph.sh bfs L push/baseline 30`.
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
