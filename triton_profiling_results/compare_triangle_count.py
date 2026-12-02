"""Validate and time triangle-counting versions with the framework."""

import argparse
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hpcagent_bench.categories import Preset
from hpcagent_bench.frameworks.benchmark import Benchmark
from hpcagent_bench.frameworks.framework import load_impl
from hpcagent_bench.frameworks.test import Test
from hpcagent_bench.frameworks.triton_framework import TritonFramework


POSTFIXES = {
    "baseline": "triton", "opt1": "triton_opt1", "opt2": "triton_opt2",
    "opt3": "triton_opt",
}
SELECTIONS = {
    "all": ("baseline", "opt1", "opt2", "opt3"),
    "both": ("baseline", "opt3"),
    "baseline": ("baseline",),
    "opt1": ("opt1",),
    "opt2": ("opt2",),
    "opt3": ("opt3",),
    "opt": ("opt3",),
}


class TriangleComparison(TritonFramework):
    def __init__(self, implementation):
        super().__init__("triton")
        self.implementation = implementation

    def implementations(self, bench):
        baseline = super().implementations(bench)[0][0]
        return [
            (baseline if name == "baseline" else load_impl(bench, POSTFIXES[name]), name)
            for name in SELECTIONS[self.implementation]
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("S", "M", "L", "XL"), default="M")
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--implementation", choices=tuple(SELECTIONS), default="all")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    # All versions use the same inputs, compiled oracle, and framework timers.
    results = Test(Benchmark("triangle_count"), TriangleComparison(args.implementation)).run(
        preset=Preset[args.preset],
        validate=True,
        repeat=args.repeat,
        ignore_errors=False,
        datatype="float64",
    )
    names = SELECTIONS[args.implementation]
    if any(not results.get(name, {}).get("validated") for name in names):
        raise SystemExit("Validation failed; no speedup reported.")

    for metric, label in (("python", "Host wall"), ("native", "GPU event")):
        timings = {name: median(results[name][metric]) for name in names}
        summary = ", ".join(f"{name}={value:.6f} ms" for name, value in timings.items())
        print(f"{label} median per complete call: {summary}")
        if "baseline" in timings:
            for name in names:
                if name != "baseline":
                    print(f"{label} {name} speedup vs baseline: {timings['baseline'] / timings[name]:.3f}x")
        for previous, current in (("opt1", "opt2"), ("opt2", "opt3")):
            if previous in timings and current in timings:
                print(f"{label} {current} speedup vs {previous}: {timings[previous] / timings[current]:.3f}x")


if __name__ == "__main__":
    main()
