"""Build the report figures from committed Phase 3, 5 and 6 data.

From the repo root, with the pinned CPU image:
    VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh results/phase7/plot_report.py
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
MODEL = "Llama-3.1-8B-Instruct"
DP = "#4c72b0"
PD = "#c46d3e"
INK = "#263548"


def save(fig, path):
    fig.savefig(OUT / path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def kv_comparison():
    fig, ax = plt.subplots(figsize=(8, 4.1), layout="constrained")
    for phase, topology, color, marker in [
        (3, "2gpu-1p1d", "#617b9e", "o"),
        (5, "2gpu-1p1d", "#328376", "s"),
        (6, "4gpu-1p3d", PD, "^"),
    ]:
        rows = json.loads((RESULTS / f"phase{phase}" / "kv_model.json").read_text())
        (run,) = (
            row for row in rows
            if row["model"].split("/")[-1] == MODEL and row["kv_buffer_device"] == "cuda"
            and row["topology"] == topology
        )
        length = [row["prompt_tokens"] for row in run["per_length"]]
        bandwidth = run["transfer_fit"]["bandwidth_mb_per_s"]
        ax.plot(length, [row["xfer_ms"] for row in run["per_length"]], marker=marker,
                color=color, label=f"Phase {phase}: KV cache transfer · {bandwidth:.0f} MB/s fit")
        # All three prefill curves agree within 1% at 4,096 and 8,000 tokens.
        if phase == 6:
            ax.plot(length, [row["prefill_ms"] for row in run["per_length"]], marker=".",
                    linestyle="--", color=INK, label="Local prefill (builds KV cache, Phase 6)")
    ax.set(title="KV cache transfer time over UCX TCP", xlabel="Prompt length (tokens)",
           ylabel="Median time (ms)", xlim=(0, 8300), ylim=(0, 3300))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend(loc="upper left", frameon=False)
    save(fig, "kv_transfer_comparison.png")


def topology_comparison():
    path = RESULTS / "phase6" / MODEL / "points.csv"
    with path.open(newline="") as file:
        points = {
            (row["topology"], row["workload"], float(row["request_rate"])): row
            for row in csv.DictReader(file)
        }
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.75), layout="constrained")
    fig.suptitle("Four RTX 4090s: smoother decode, slower first token", fontweight="bold")
    panels = [
        ("Probe throughput", "Completed requests/s", "request_throughput", 2,
         [("decode_heavy", float("inf")), ("sharegpt", float("inf"))],
         ["Decode-heavy", "ShareGPT"]),
        ("Time to first token", "Median (ms)", "median_ttft_ms", 0,
         [("decode_heavy", 3.39)], ["Decode-heavy\n3.39 req/s"]),
        ("Inter-token latency", "p99 (ms)", "p99_itl_ms", 1,
         [("decode_heavy", 3.39)], ["Decode-heavy\n3.39 req/s"]),
    ]
    for ax, (title, units, metric, digits, keys, labels) in zip(axes, panels, strict=True):
        ax.set(title=title, ylabel=units, xticks=range(len(keys)), xticklabels=labels)
        for offset, topology, color, name in [
            (-0.19, "4gpu-agg-dp4", DP, "DP4: aggregated"),
            (0.19, "4gpu-1p3d", PD, "1P3D: split"),
        ]:
            values = [float(points[topology, workload, rate][metric]) for workload, rate in keys]
            bars = ax.bar([i + offset for i in range(len(keys))], values, width=0.34,
                          color=color, label=name)
            ax.bar_label(bars, fmt=f"%.{digits}f", padding=3, color=INK)
        ax.set_xlim(-0.55, len(keys) - 0.45)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    save(fig, "four_gpu_tradeoff.png")


if __name__ == "__main__":
    plt.rcParams.update({
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e4e9ef",
    })
    kv_comparison()
    topology_comparison()
