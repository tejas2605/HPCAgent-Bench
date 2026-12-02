"""Plot recorded triangle-counting speedups; does not execute any kernels."""

import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, StrMethodFormatter


def main():
    folder = Path(__file__).resolve().parent
    data = json.loads((folder / "triangle_count_plot_data.json").read_text())
    stages = (
        ("baseline", "baseline", "P", "#c9db94", -0.30),
        ("opt1", "opt1: fixed phase 1", "D", "#637e37", -0.10),
        ("opt2", "opt2: short-list search", "s", "#b2bc1c", 0.10),
        ("opt3", "opt3: two lanes/edge", "o", "#ffb777", 0.30),
    )

    # Every stage uses the same three comparison runs.
    times = {name: median(run[name] for run in data["runs"]) for name, *_ in stages}
    speedups = {name: times["baseline"] / value for name, value in times.items()}

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelsize": 12,
        "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    fig.subplots_adjust(left=0.19, right=0.97, top=0.96, bottom=0.28)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.56, 0.56)
    ax.set_ylim(0.8, 2.0)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}×"))
    ax.grid(axis="y", which="major", color="#dfe2e7", linewidth=0.8)
    ax.grid(axis="y", which="minor", color="#f0f1f4", linewidth=0.6)
    ax.axhline(1.0, color="#c9db94", linewidth=1.4, zorder=2)

    for name, label, marker, color, position in stages:
        speedup = speedups[name]
        ax.scatter(
            position, speedup, s=85 if marker == "P" else 65,
            marker=marker, color=color, edgecolors="none", label=label, zorder=3,
        )
        ax.annotate(
            f"{speedup:.2f}×", (position, speedup), xytext=(0, 11),
            textcoords="offset points", ha="center", va="bottom",
            fontsize=10, color="#333333",
        )
        print(f"{name}: {times[name]:.6f} ms, {speedup:.3f}x")

    ax.set_xticks([0], ["triangle count"])
    ax.tick_params(axis="x", length=0, pad=12)
    ax.tick_params(axis="y", which="both", color="#777777")
    ax.set_ylabel("Speedup over\nTriton baseline", labelpad=10)
    for spine in ax.spines.values():
        spine.set_color("#c8ccd2")
        spine.set_linewidth(0.9)

    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
        frameon=False, fontsize=9, columnspacing=1.1, handletextpad=0.4,
    )
    output = folder / "plots"
    output.mkdir(exist_ok=True)
    for extension in ("png", "pdf"):
        path = output / f"triangle_count_speedup.{extension}"
        fig.savefig(path, dpi=400, bbox_inches="tight", facecolor="white")
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
