# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plot triangle-count optimization progress and final speedups in the repository's paper style."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter

from hpcagent_bench.stats import palette, style, summary

ROOT = Path(__file__).resolve().parents[1]
DPI = 400
VALUE_PT = 5.5
STAGES = ("Baseline", "Work mapping", "Fixed search", "Shorter list", "Subwarp", "Final")
SERIES = {
    "edge_parallel": {
        "label": "Edge Parallel",
        "colour": palette.colormap_slot(palette.TAB20, 0),
        "marker": palette.markers()[0],
        "versions": ("opt1", "opt2", "opt3", "opt4", "final"),
    },
    "vertex_parallel": {
        "label": "Vertex Parallel",
        "colour": palette.colormap_slot(palette.TAB20, 2),
        "marker": palette.markers()[1],
        "versions": ("opt2", "opt3", "opt4", "opt5", "final"),
    },
}


def progression_data(results: Path) -> pd.DataFrame:
    rows = []
    for family, series in SERIES.items():
        rows.append(
            dict(
                family=family,
                stage=STAGES[0],
                version="baseline",
                speedup=1.0,
                low=1.0,
                high=1.0,
                calls=0,
                method="identity",
                baseline_ms=np.nan,
                candidate_ms=np.nan,
            )
        )
        for stage, version in zip(STAGES[1:], series["versions"], strict=True):
            path = results / family / f"compare_L_{version}.txt"
            samples = {}
            for line in path.read_text().splitlines():
                name, separator, values = line.partition(" samples (ms): ")
                if separator:
                    samples[name] = np.fromstring(values, sep=",")
            baseline = samples["baseline"]
            candidate = samples[f"{family}/{version}"]
            baseline_ms, candidate_ms = float(np.median(baseline)), float(np.median(candidate))
            point = baseline_ms / candidate_ms
            interval = summary.rep_interval(
                point, summary.rep_replicates([(candidate, baseline)], seed=0), confidence=0.95
            )
            rows.append(
                dict(
                    family=family,
                    stage=stage,
                    version=version,
                    speedup=point,
                    low=interval.low,
                    high=interval.high,
                    calls=len(candidate),
                    method=interval.method,
                    baseline_ms=baseline_ms,
                    candidate_ms=candidate_ms,
                )
            )
    return pd.DataFrame(rows)


def final_data(results: Path) -> pd.DataFrame:
    source = pd.read_csv(results / "compare_L_XL_seeds0-4.csv")
    rows = []
    for workload in ("L", "XL"):
        graphs = source.loc[source.workload == workload].sort_values("seed")
        for family, column in (("edge_parallel", "edge_speedup"), ("vertex_parallel", "vertex_speedup")):
            point = summary.geomean(graphs[column].to_numpy())
            for seed, speedup in zip(graphs.seed, graphs[column], strict=True):
                rows.append(
                    dict(
                        workload=workload,
                        family=family,
                        seed=int(seed),
                        speedup=float(speedup),
                        geomean=point,
                        seeds=len(graphs),
                    )
                )
    return pd.DataFrame(rows)


def panel(width: float, title: str, minimum: float, height: float = 2.85) -> tuple[Figure, Axes]:
    style.apply()
    scale = style.PRINT_SCALE
    fig, ax = plt.subplots(figsize=(width, height), dpi=DPI)
    fig.subplots_adjust(left=0.58 / width, right=0.97, bottom=0.21, top=0.88)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(style.INK)
        spine.set_linewidth(0.6)
    ax.set_title(title, loc="left", fontsize=scale.title_pt, pad=6)
    ax.set_ylabel("Speedup over Baseline", fontsize=scale.label_pt, labelpad=2)
    ax.tick_params(labelsize=scale.tick_pt, width=0.5, length=3)
    ax.yaxis.set_major_locator(FixedLocator(np.log2([1.0, 1.25, 1.5, 2.0, 2.5, 3.0])))
    ax.yaxis.set_major_formatter(FuncFormatter(style.log2_ratio_tick))
    ax.set_ylim(np.log2(minimum), np.log2(3.0))
    ax.grid(axis="y", linewidth=0.4)
    ax.axhline(0.0, color=style.REFERENCE, linewidth=0.8, linestyle=(0, (3, 3)), zorder=2)
    return fig, ax


def progression_figure(data: pd.DataFrame) -> Figure:
    fig, ax = panel(style.ICLR_TEXT_WIDTH_IN, "Optimization Progression (L, Seed 0)", 0.78)
    scale = style.PRINT_SCALE
    x = np.arange(len(STAGES))
    handles = []
    for family, series in SERIES.items():
        points = data.loc[data.family == family].set_index("stage").loc[list(STAGES)]
        y = np.log2(points.speedup.to_numpy())
        (line,) = ax.plot(
            x,
            y,
            color=series["colour"],
            marker=series["marker"],
            markersize=scale.marker_size * 0.8,
            linewidth=scale.line_width,
            linestyle="-" if family == "edge_parallel" else "--",
            markerfacecolor="white",
            markeredgewidth=0.9,
            label=series["label"],
            zorder=4,
        )
        handles.append(line)
        ax.errorbar(
            x[1:],
            y[1:],
            yerr=np.vstack((y[1:] - np.log2(points.low.to_numpy()[1:]), np.log2(points.high.to_numpy()[1:]) - y[1:])),
            fmt="none",
            ecolor=style.INK,
            elinewidth=0.9,
            capsize=4.0,
            capthick=0.9,
            zorder=6,
        )
        other_family = next(name for name in SERIES if name != family)
        other_points = data.loc[data.family == other_family].set_index("stage").loc[list(STAGES)]
        for index in range(1, len(STAGES)):
            above = points.speedup.iloc[index] >= other_points.speedup.iloc[index]
            bound = points.high.iloc[index] if above else points.low.iloc[index]
            offset = 4
            ax.annotate(
                f"{points.speedup.iloc[index]:.2f}x",
                (x[index], np.log2(bound)),
                xytext=(0, offset if above else -offset),
                textcoords="offset points",
                color=series["colour"],
                fontsize=VALUE_PT,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.1),
                ha="center",
                va="bottom" if above else "top",
            )
    ax.annotate(
        "1.00x",
        (x[0], 0.0),
        xytext=(0, 4),
        textcoords="offset points",
        color=style.INK,
        fontsize=VALUE_PT,
        ha="center",
        va="bottom",
    )
    ax.set_xticks(x, [stage.replace(" ", "\n") for stage in STAGES])
    ax.tick_params(axis="x", length=3, pad=4)
    ax.set_xlim(-0.25, 5.35)
    ax.legend(handles=handles, loc="upper left", fontsize=scale.legend_pt, frameon=False)
    fig.text(
        0.5,
        0.045,
        "Black whiskers: 95% timing-bootstrap CI; 30 calls per implementation.",
        ha="center",
        va="bottom",
        fontsize=scale.legend_pt,
    )
    return fig


def workload_figure(data: pd.DataFrame) -> Figure:
    fig, ax = panel(2.85, "Workload Variation", 1.5, height=2.2)
    fig.subplots_adjust(bottom=0.12)
    scale = style.PRINT_SCALE
    handles = []
    for family, offset in (("edge_parallel", -0.10), ("vertex_parallel", 0.10)):
        series = SERIES[family]
        fill = palette.lighten(series["colour"], 1)
        handles.append(Patch(facecolor=fill, edgecolor=series["colour"], label=series["label"]))
        for index, workload in enumerate(("L", "XL")):
            points = data.loc[(data.family == family) & (data.workload == workload)].sort_values("seed")
            point = float(points.geomean.iloc[0])
            x = index * 0.6 + offset
            ax.bar(
                x,
                np.log2(point / 1.5),
                bottom=np.log2(1.5),
                width=0.18,
                facecolor=fill,
                edgecolor=series["colour"],
                linewidth=0.7,
                zorder=3,
            )
            height = np.log2(point)
            ax.errorbar(
                x,
                height,
                yerr=np.array([[height - np.log2(points.speedup.min())], [np.log2(points.speedup.max()) - height]]),
                fmt="none",
                ecolor=style.INK,
                elinewidth=0.9,
                capsize=3.5,
                capthick=0.9,
                zorder=5,
            )
            ax.annotate(
                f"{point:.2f}x",
                (x, np.log2(points.speedup.max())),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=VALUE_PT,
            )
    ax.set_xticks([0, 0.6], ["L", "XL"])
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.28, 0.88)
    ax.legend(
        handles=handles,
        loc="upper left",
        ncol=2,
        fontsize=scale.legend_pt,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.4,
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/triangle_count")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    progression = progression_data(args.results)
    final = final_data(args.results)
    progression.to_csv(args.out / "triangle_count_progression.csv", index=False, float_format="%.6f")
    final.to_csv(args.out / "triangle_count_workload_variation.csv", index=False, float_format="%.6f")
    style.save(
        progression_figure(progression),
        args.out / "triangle_count_progression",
        fixed=True,
        print_size=True,
        dpi=DPI,
    )
    style.save(
        workload_figure(final), args.out / "triangle_count_workload_variation", fixed=True, print_size=True, dpi=DPI
    )
    print(f"Saved both figures (PDF/PNG) and their plotted data to {args.out}")


if __name__ == "__main__":
    main()
