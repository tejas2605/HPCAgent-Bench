# Triangle-counting optimization results

RTX 5060 Ti; preset M (`NV=8192`, `NE=196608`); int64 graph data; input seed 0.
Complete-call speedups use normal comparison runs with 30 timed repetitions and median GPU-event times.

| Version | Change | Complete-call speedup vs baseline | Profiled counting kernel (µs) | Correctness |
| --- | --- | ---: | ---: | --- |
| baseline | One edge per logical position; dynamic phase-1 termination | 1.00× | 302.56 | S/M passed |
| opt1 | Five masked phase-1 steps; remove repeated termination reductions | ≈1.34× | 196.19 | S/M passed |
| opt2 | Six-step direct binary search with int32 local bounds; opt1 fallback for longer lists | ≈1.75× | 115.52 | S/M passed |
| opt3 | Two cooperating lanes per edge; retain opt2's searches | ≈1.80× | 112.03 | M passed |

**opt1:** Searching 32 samples needs at most five steps. Replace phase 1's
`while tl.sum(searching) > 0` with five fixed iterations, masking completed searches.
This removes repeated block-wide loop-control reductions; phase 2 and the counting algorithm stay the same.

**opt2:** If every search list in a block has at most 63 elements, use six masked
ordinary binary-search steps with int32 local bounds and midpoint. This skips
sample/bucket calculations and phase-2 termination reductions. Global offsets and
counts remain int64; other blocks retain opt1's two-phase search.

**opt3:** Split each edge's lookup keys across two lanes, with 64 edges per block.
Reduce the lane counts per edge, then per block. This improves contiguous lookup reads.

`opt2` is ≈1.31× faster than opt1. Across the latest two comparison runs, the medians
of the GPU-event medians were baseline=0.450728 ms, opt1=0.337240 ms, opt2=0.257584 ms.
Opt2's per-run speedup versus baseline ranged from 1.733× to 1.767×.
Profiled kernel durations are separate single-invocation measurements, not used to calculate complete-call speedups.

Key evidence for `opt1`: branch instructions fell from 5,574,902 to 2,497,706 (55.2% fewer).
Occupancy stayed near 90%; excessive memory sectors stayed at 47%.

Opt2 profile: 3,836,064 branch instructions, 46 registers/thread, 76.67% occupancy,
and no spilling. Register allocation did not decrease with int32 local bounds.
Excessive memory sectors remain at 47%.

Opt3 gives a marginal ≈1.01× speedup over opt2. Across three comparison runs, the
medians of the GPU-event medians were baseline=0.439024 ms, opt2=0.247456 ms,
opt3=0.244560 ms. Excessive sectors fell to 32%; registers/thread=42, occupancy=79.03%.

**Unsuccessful experiment (opt4):** Compare four lookup keys against up to 64 search
elements per edge, processing eight edges per program. M validation passed, but GPU-event
time was 2.497312 ms versus 0.248480 ms for opt3 (≈10× slower). Registers/thread rose
from 42 to 200 and occupancy fell from 79.03% to 16.39%. This implementation was
discarded; the working file uses opt3 again.

**Arithmetic tuning (reverted):** Midpoint shifts and narrower integer arithmetic
passed M validation but gave 1.016× and 0.974× GPU-event speedups versus opt3 in two
runs. No consistent improvement; retain the original opt3. Further tested tuning
showed diminishing returns on this workload; this does not establish an absolute
performance limit.

**Launch tuning (reverted):** One warp and 16 edges per block passed initial and
later-call M validation. GPU-event time was 0.261920 ms versus 0.256256 ms for
four warps and 64 edges (0.978× speedup, ≈2.2% slower in this run). Restore the
four-warp, 64-edge opt3 configuration; the search algorithm was unchanged.

Reports: [baseline](triangle_count_M_baseline/), [opt1](triangle_count_M_opt1/), [opt2](triangle_count_M_opt2/), [opt3](triangle_count_M_opt3/), [unsuccessful opt4](triangle_count_M_opt4/).
Append one row per optimization; keep timing scope and workload fixed for plots.

Plot: [PNG](plots/triangle_count_speedup.png) · [PDF](plots/triangle_count_speedup.pdf).
It uses a common three-run comparison batch from
[the recorded timings](triangle_count_plot_data.json), giving 1.33×, 1.77×, and 1.80×.
Small differences from earlier summaries above reflect different measurement batches.
Regenerate with `python triton_profiling_results/plot_triangle_count.py`; no GPU needed.
