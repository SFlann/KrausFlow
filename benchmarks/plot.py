"""Regenerate all README figures directly from the retained timing records."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parent
INK = "#122A42"
MUTED = "#486177"
GRID = "#DCE6EB"
TEAL = "#00796B"
BLUE = "#3757AE"
ORANGE = "#AD4F1D"
PURPLE = "#8652A3"
BG = "#FAFCFD"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": GRID,
        "axes.facecolor": BG,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.labelpad": 9,
        "xtick.major.pad": 8,
        "ytick.major.pad": 8,
        "legend.frameon": False,
    }
)


def data(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text())


def canvas(title, subtitle, number, height=5):
    f = plt.figure(figsize=(11.4, height), facecolor=BG)
    f.text(0.046, 0.93, f"KRAUSFLOW    /    {number:02d}", color=TEAL, fontsize=10, weight="bold")
    f.text(0.95, 0.93, "APPLE SILICON     •     1 THREAD", ha="right", fontsize=9, color=MUTED)
    f.text(0.045, 0.83, title, weight="bold", fontsize=19)
    f.text(0.046, 0.765, subtitle, fontsize=11.5, color=MUTED)
    return f


def axis(f, rect):
    ax = f.add_axes(rect)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    return ax


def save(f, name, note):
    f.text(0.046, 0.036, note, fontsize=9.5, color=MUTED)
    (ROOT / "figures").mkdir(exist_ok=True)
    f.savefig(ROOT / "figures" / (name + ".png"), dpi=180)
    plt.close(f)


def series(ax, x, y, label, color, marker):
    ax.plot(x, y, lw=2.5, marker=marker, ms=7, color=color, label=label, clip_on=False)


def language():
    rows = [r for r in data("languages")["rows"] if r["model"] == "Damping"]
    f = canvas(
        "One damping algorithm, two NumPy baselines",
        "Median time per layer  ·  identical states and draws  ·  lower is faster",
        1,
        5.95,
    )
    ax = axis(f, [0.105, 0.196, 0.375, 0.393])
    bars = axis(f, [0.582, 0.196, 0.362, 0.393])
    panel_title(ax, "Across sizes  ·  µs, log scale")
    panel_title(bars, "Detail at 18 qubits  ·  µs")
    x = [r["n"] for r in rows]
    ax.set_yscale("log")
    ax.set(xticks=x, xlim=(5.7, 18.3), ylim=(0.25, 275000), xlabel="Qubits")
    ticks = [1, 10, 100, 1000, 10000, 100000]
    ax.set_yticks(ticks, [f"{t:,}" for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    bars.grid(False)
    bars.grid(axis="x", color=GRID)
    bars.set_yticks([])
    bars.set_ylim(-0.6, 2.65)
    bars.set_xlabel("Time per layer")
    methods = [
        ("Python", "Python", ORANGE, "^"),
        ("NumPy abs", "NumPy · abs²", PURPLE, "D"),
        ("NumPy components", "NumPy · Re² + Im²", BLUE, "s"),
        ("KrausFlow", "KrausFlow", TEAL, "o"),
    ]
    for j, (key, label, color, marker) in enumerate(methods):
        times = np.array([r["microseconds"][key] for r in rows])
        y = np.median(times, axis=1)
        series(ax, x, y, label, color, marker)
        if j == 0:
            ax.annotate(
                f"{y[-1]:,.0f} µs",
                (x[-1], y[-1]),
                xytext=(-10, 6),
                textcoords="offset points",
                va="center",
                ha="right",
                color=color,
                weight="bold",
            )
            continue
        pos = 3 - j
        bars.barh(pos, y[-1], height=0.42, color=color)
        bars.text(0, pos + 0.30, label, color=color, weight="bold", va="bottom", fontsize=10.5)
        bars.annotate(
            f"{y[-1]:,.0f}",
            (y[-1], pos),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            weight="bold",
            color=color,
        )
    bars.set_xlim(0, bars.get_xlim()[1] * 1.14)
    f.legend(
        *ax.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.697),
        ncol=4,
        fontsize=10.5,
        columnspacing=1.9,
    )
    save(
        f,
        "languages",
        f"{rows[0]['repeats']} matched batches per size. Both NumPy versions use the same sampler. Only the population calculation changes.",
    )


def cost():
    f = canvas(
        "Where combining qubits pays off",
        "Left  ·  18-qubit state, variable active count                         Right  ·  two protected bits at every width",
        2,
        5.4,
    )
    a = axis(f, [0.085, 0.21, 0.37, 0.415])
    b = axis(f, [0.588, 0.21, 0.36, 0.415])
    arr = np.array(data("sequential")["samples"])
    active = [1, 2, 4, 8, 16]
    for index, label, color, mark in [(2, "Direct C++", BLUE, "s"), (3, "KrausFlow", TEAL, "o")]:
        y = [np.median(arr[arr[:, 0] == k, index]) for k in active]
        series(a, active, y, label, color, mark)
    a.set(
        xlim=(0.7, 16.35),
        ylim=(0, max(4.1, 1.12 * np.median(arr[arr[:, 0] == 16, 2]))),
        xticks=active,
        yticks=[0, 1, 2, 3, 4],
        xlabel="Active qubits",
        ylabel="Milliseconds per layer",
    )
    a.legend(
        loc="lower left", ncol=2, bbox_to_anchor=(-0.06, 1.015), columnspacing=1.1, fontsize=10
    )
    a.axvspan(0.7, 2.05, color=BLUE, alpha=0.065, lw=0)
    a.annotate(
        f"{np.median(arr[arr[:, 0] == 16, 4]):.2f}× at 16",
        (16, np.median(arr[arr[:, 0] == 16, 3])),
        xytext=(-2, 17),
        textcoords="offset points",
        ha="right",
        weight="bold",
        color=TEAL,
    )
    q = data("qulacs")["intervals"]
    for key, label, color, mark in [
        ("qulacs", "Qulacs", ORANGE, "^"),
        ("cpp", "KrausFlow", TEAL, "o"),
    ]:
        y = [r["median_batch_ns"][key] / r["intervals_per_batch"] / 1000 for r in q.values()]
        series(b, [int(v) for v in q], y, label, color, mark)
    b.set_yscale("log")
    b.set(
        xlim=(5.7, 18.3),
        ylim=(0.5, 50000),
        xticks=[6, 10, 14, 18],
        xlabel="Total qubits",
        ylabel="µs per layer · log scale",
    )
    b.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    b.yaxis.set_minor_locator(NullLocator())
    b.legend(
        loc="lower left", ncol=2, bbox_to_anchor=(-0.05, 1.015), columnspacing=1.2, fontsize=10
    )
    b.annotate(
        f"{q['18']['median_speedup']:.2f}× at 18",
        (18, q["18"]["median_batch_ns"]["cpp"] / q["18"]["intervals_per_batch"] / 1000),
        xytext=(0, -54),
        textcoords="offset points",
        ha="right",
        color=TEAL,
        weight="bold",
    )
    save(
        f,
        "fusion",
        "Left uses identical precomputed uniforms. Right includes random generation for each implementation. Ratios are paired medians.",
    )


def general():
    rows = [r for r in data("languages")["rows"] if r["n"] == 18]
    f = canvas(
        "Four noise channels on the same 18-qubit state",
        "Layer times in milliseconds  ·  paired speedups compare the same algorithm on the same draws",
        3,
        5.65,
    )
    # Put the medians beside ratios so nearby times remain legible on small screens.
    table = f.add_axes([0.046, 0.195, 0.554, 0.439])
    table.set_axis_off()
    table.set(xlim=(0, 1), ylim=(-0.55, 3.7))
    table.text(0, 3.66, "Channel", color=MUTED, fontsize=10.5)
    columns = [
        (0.41, "Python", "Python", ORANGE),
        (0.61, "NumPy abs", "abs²", PURPLE),
        (0.81, "NumPy components", "Re² + Im²", BLUE),
        (0.99, "KrausFlow", "C++", TEAL),
    ]
    for x, _, label, color in columns:
        table.text(x, 3.66, label, color=color, fontsize=10.5, ha="right", weight="bold")
    ax = axis(f, [0.655, 0.195, 0.285, 0.439])
    ax.set(yticks=[], ylim=(-0.55, 3.7))
    ax.grid(axis="x", color=GRID)
    ax.axvline(1, ymax=0.945, color=MUTED, ls="--", lw=1.25)
    ax.text(
        0,
        3.66,
        "NumPy time ÷ C++ time",
        color=INK,
        fontsize=10.5,
        weight="bold",
        bbox={"fc": BG, "ec": "none", "pad": 2},
    )
    for i, row in enumerate(rows):
        y = len(rows) - 1 - i
        table.axhline(y + 0.48, lw=0.85, color=GRID)
        table.text(0, y, row["model"], va="center", weight="bold", fontsize=11.5)
        times = row["microseconds"]
        for x, key, _, color in columns:
            v = np.median(times[key]) / 1000
            table.text(
                x,
                y,
                f"{v:,.2f}",
                va="center",
                ha="right",
                color=color,
                weight="bold",
                fontsize=11.5,
            )
        for key, color, shift, marker in [
            ("NumPy abs", PURPLE, 0.16, "D"),
            ("NumPy components", BLUE, -0.16, "s"),
        ]:
            ratios = np.array(times[key]) / times["KrausFlow"]
            lo, mid, hi = np.quantile(ratios, [0.25, 0.5, 0.75])
            ax.errorbar(
                mid,
                y + shift,
                xerr=[[mid - lo], [hi - mid]],
                color=color,
                marker=marker,
                capsize=3,
                ms=6,
                elinewidth=1.6,
            )
            ax.annotate(
                f"{mid:.2f}×",
                (hi, y + shift),
                xytext=(7, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                color=color,
                weight="bold",
                fontsize=10,
            )
    ax.set_xlim(0, max(2.5, ax.get_xlim()[1] * 1.19))
    ticks = np.arange(1, ax.get_xlim()[1], 1)
    ax.set_xticks(ticks, [f"{t:g}×" for t in ticks])
    save(
        f,
        "channels",
        "Purple and blue show the two NumPy baselines. Points give paired medians, whiskers the middle 50%. Above 1× favors C++.",
    )


def sparse():
    f = canvas(
        "How sparsity changes the result",
        "14 qubits  ·  time per damping layer in microseconds  ·  logarithmic axes",
        4,
        6.1,
    )
    d = np.array(data("ustc")["samples"])
    for idx, p in enumerate([0.01, 0.25]):
        ax = axis(f, [0.102 + idx * 0.466, 0.19, 0.365, 0.39])
        ds = d[d[:, 1] == p]
        x = np.unique(ds[:, 0])
        ax.set_xscale("log", base=4)
        ax.set_yscale("log")
        ax.set(xlim=(3.3, 20500), ylim=(0.18, 80000), xlabel="Occupied basis states")
        ax.set_xticks(x, ["4", "16", "64", "256", "1,024", "4,096", "16,384"])
        ax.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.text(
            0, 1.07, f"{p:.0%} loss per qubit", transform=ax.transAxes, weight="bold", fontsize=12
        )
        for c, lab, color, m in [
            (4, "KrausFlow", TEAL, "o"),
            (5, "Dense auxiliary", BLUE, "s"),
            (6, "USTC sparse", ORANGE, "^"),
        ]:
            y = [np.median(ds[ds[:, 0] == n, c]) for n in x]
            series(ax, x, y, lab, color, m)
        ax.plot(
            x,
            [np.mean(ds[ds[:, 0] == n, 6]) for n in x],
            ls="--",
            color=PURPLE,
            marker="D",
            ms=5,
            mfc=BG,
            mew=1.4,
            label="USTC mean",
        )
        if not idx:
            f.legend(
                *ax.get_legend_handles_labels(),
                loc="center",
                bbox_to_anchor=(0.5, 0.699),
                ncol=4,
                fontsize=10.5,
            )
    save(
        f,
        "sparsity",
        "Solid lines show medians of 48 layers. Dashed lines expose costly candidate layers. One coherent column, no QRAM routing or pruning.",
    )


def mps_times(rows, method, field="total_ns"):
    return np.array([[trial["records"][method][field] for trial in r["samples"]] for r in rows])


def panel_title(ax, title):
    ax.text(0, 1.075, title, transform=ax.transAxes, weight="bold", fontsize=12)


def mps_sweeps(f, ax, rows, x, ticks, xlabel):
    # A small horizontal offset keeps near-identical medians visible at each size.
    for offset, key, lab, color, marker in [
        (-0.085, "gates", "ITensor gates", ORANGE, "^"),
        (0, "julia", "ITensor + direct Julia", BLUE, "s"),
        (0.085, "krausflow", "ITensor + KrausFlow", TEAL, "o"),
    ]:
        vals = mps_times(rows, key) * 1e-6
        ax.plot(
            x + offset,
            np.median(vals, axis=1),
            color=color,
            lw=1.75,
            marker=marker,
            mec=BG,
            mew=0.85,
            ms=7.5,
            label=lab,
        )
    ax.set(xlim=(x[0] - 0.25, x[-1] + 0.25), xlabel=xlabel)
    ax.set_xticks(x, ticks)
    f.legend(
        *ax.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.699),
        ncol=3,
        fontsize=10.5,
    )


def itensor():
    result = data("itensor")
    rows = [r for r in result["rows"] if r["width"] == 1]
    meta = result["metadata"]
    chi = [r["chi"] for r in rows]
    x = np.arange(len(rows))
    f = canvas(
        "Most of a one-site sweep happens outside the noise kernel",
        f"{meta['qubits']} qubits  ·  one qubit per MPS tensor  ·  independent amplitude damping",
        5,
        6.1,
    )
    a = axis(f, [0.086, 0.197, 0.366, 0.385])
    b = axis(f, [0.565, 0.197, 0.39, 0.385])
    panel_title(a, "Median sweep time  ·  ms, log scale")
    panel_title(b, "Median time shares with KrausFlow")
    mps_sweeps(f, a, rows, x, chi, "Bond dimension χ")
    a.set_yscale("log")
    a.set_yticks([2, 5, 10, 20, 50, 100, 200], ["2", "5", "10", "20", "50", "100", "200"])
    a.yaxis.set_minor_locator(NullLocator())
    total = mps_times(rows, "krausflow")
    move = np.median(100 * mps_times(rows, "krausflow", "move_ns") / total, axis=1)
    kernel = np.median(100 * mps_times(rows, "krausflow", "kernel_ns") / total, axis=1)
    b.bar(x, move, color="#415B75", width=0.72)
    b.bar(x, 100 - move - kernel, bottom=move, color="#BDCFD9", width=0.72)
    b.bar(x, kernel, bottom=100 - kernel, color=TEAL, width=0.72)
    for i, share in enumerate(move):
        b.text(
            i,
            0.5 * share,
            f"{share:.0f}%",
            color="white",
            ha="center",
            va="center",
            weight="bold",
            fontsize=10,
        )
        b.text(i, 103, f"{kernel[i]:.1f}%", color=TEAL, ha="center", weight="bold", fontsize=9)
    b.set(xlim=(-0.56, x[-1] + 0.56), ylim=(0, 113), xlabel="Bond dimension χ")
    b.set_xticks(x, chi)
    b.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
    save(
        f,
        "itensor",
        f"{meta['repeats']} matched sweeps per point. Dark bars show ITensor center moves, teal shows the C++ call and pale bars show the remainder.",
    )


def itensor_blocks():
    result = data("itensor")
    rows = [r for r in result["rows"] if r["chi"] == 16]
    x = np.array([r["width"] for r in rows])
    f = canvas(
        "A faster local update can leave the full sweep almost unchanged",
        f"{result['metadata']['qubits']} qubits  ·  bond dimension 16  ·  adjacent qubits already grouped into tensors",
        6,
        6.1,
    )
    a = axis(f, [0.082, 0.197, 0.368, 0.385])
    b = axis(f, [0.558, 0.197, 0.395, 0.385])
    panel_title(a, "Median sweep time  ·  ms, log scale")
    panel_title(b, "Direct Julia time ÷ KrausFlow time")
    mps_sweeps(f, a, rows, x, x, "Qubits per tensor")
    a.set_yscale("log")
    a.set_yticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
    a.yaxis.set_minor_locator(NullLocator())
    b.axhline(1, xmax=0.76, ls="--", color=MUTED, lw=1.2)
    for key, label, color, marker, offset in [
        ("kernel_ns", "Local call", TEAL, "o", -0.07),
        ("total_ns", "Full sweep", INK, "s", 0.07),
    ]:
        ratios = mps_times(rows, "julia", key) / mps_times(rows, "krausflow", key)
        lo, y, hi = np.quantile(ratios, [0.25, 0.5, 0.75], axis=1)
        b.errorbar(
            x + offset,
            y,
            yerr=[y - lo, hi - y],
            lw=2,
            color=color,
            marker=marker,
            ms=6,
            elinewidth=1.4,
            capsize=3,
        )
        b.annotate(
            f"{label}\n{y[-1]:.2f}×",
            (x[-1] + offset, y[-1]),
            xytext=(10, 0),
            bbox={"fc": BG, "ec": "none", "pad": 1.5},
            textcoords="offset points",
            va="center",
            color=color,
            weight="bold",
            fontsize=10,
        )
    b.set(xlim=(0.68, 10.6), xticks=x, xlabel="Qubits per tensor")
    b.set_ylim(0, max(2.1, b.get_ylim()[1] * 1.08))
    ticks = np.arange(0, b.get_ylim()[1], 0.5)
    b.set_yticks(ticks, [f"{t:g}×" for t in ticks])
    save(
        f,
        "itensor-blocks",
        "Ratios above 1× favor KrausFlow. Whiskers show the middle half of paired ratios. Grouping and splitting are outside the sweep.",
    )


def paired_ratio(ax, rows, x, key, color, label, marker, shift=0, tag=None):
    ratio = mps_times(rows, key) / mps_times(rows, "krausflow")
    lower, middle, upper = np.quantile(ratio, [0.25, 0.5, 0.75], axis=1)
    ax.errorbar(
        x + shift,
        middle,
        yerr=[middle - lower, upper - middle],
        color=color,
        label=label,
        marker=marker,
        ms=6,
        lw=2,
        elinewidth=1.35,
        capsize=3,
    )
    if tag:
        ax.annotate(
            f"{tag}\n{middle[-1]:.2f}×",
            (x[-1] + shift, middle[-1]),
            xytext=(11, 0),
            textcoords="offset points",
            va="center",
            fontsize=10.5,
            color=color,
            weight="bold",
            bbox={"fc": BG, "ec": "none", "pad": 1},
        )


def quimb():
    d = data("quimb")
    small = [r for r in d["rows"] if r["n"] <= 18]
    chain = [r for r in d["rows"] if r["n"] == 48 and r["width"] == 1]
    f = canvas(
        "Where does C++ save time in a Python simulation?",
        "Python  ·  quimb 1.14.0  ·  one qubit per tensor  ·  21 matched damping layers per point",
        7,
        6.25,
    )
    a = axis(f, [0.087, 0.193, 0.365, 0.378])
    b = axis(f, [0.566, 0.193, 0.381, 0.378])
    panel_title(a, "Same state  ·  median µs per layer")
    panel_title(b, "48 qubits  ·  NumPy time ÷ C++ time")
    x = [r["n"] for r in small]
    for key, label, color, marker in [
        ("lean", "quimb + NumPy", BLUE, "s"),
        ("dense", "Dense KrausFlow", TEAL, "o"),
    ]:
        ns = mps_times(small, key)
        series(a, x, np.median(ns, axis=1) / 1000, label, color, marker)
    a.set_yscale("log")
    a.set(xticks=x, xlim=(5.7, 18.4), ylim=(1, 3000), xlabel="Qubits  ·  MPS bond cap 16")
    a.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    a.yaxis.set_minor_locator(NullLocator())
    x = np.arange(len(chain))
    b.axhline(1, color=MUTED, lw=1.25, ls="--")
    paired_ratio(b, chain, x, "lean", BLUE, "One-site NumPy", "s", -0.065)
    paired_ratio(b, chain, x, "fused_numpy", ORANGE, "Fused NumPy", "^", 0.065)
    b.set_xticks(x, [r["chi"] for r in chain])
    b.set(xlim=(-0.3, len(chain) - 0.7), xlabel="MPS bond dimension χ")
    b.set_ylim(min(0.6, b.get_ylim()[0] - 0.04), max(2, b.get_ylim()[1] + 0.05))
    ticks = np.arange(0.75, b.get_ylim()[1], 0.25)
    b.set_yticks(ticks, [f"{t:g}×" for t in ticks])
    for ax in (a, b):
        ax.legend(
            loc="center",
            ncol=2,
            bbox_to_anchor=(0.5, 1.32),
            fontsize=10,
            columnspacing=1.25,
            handlelength=2,
            handletextpad=0.55,
        )
    save(
        f,
        "quimb",
        "Left uses a log scale and excludes conversion. Right keeps the MPS in quimb. Above 1× favors KrausFlow. Whiskers show quartiles.",
    )


def quimb_groups():
    rows = [r for r in data("quimb")["rows"] if r["n"] == 48 and r["chi"] == 16]
    julia = [r for r in data("itensor")["rows"] if r["chi"] == 16]
    x = np.array([r["width"] for r in rows])
    assert list(x) == [r["width"] for r in julia]
    f = canvas(
        "How many qubits should share a tensor?",
        "48 qubits  ·  bond dimension 16  ·  the same input tensors and draws in Python and Julia",
        8,
        6.25,
    )
    a = axis(f, [0.076, 0.193, 0.389, 0.378])
    b = axis(f, [0.56, 0.193, 0.39, 0.378])
    panel_title(a, "quimb  ·  median ms per sweep")
    panel_title(b, "Direct loop time ÷ KrausFlow time")
    for key, label, color, marker in [
        ("direct", "Sequential NumPy", BLUE, "s"),
        ("fused_numpy", "Fused NumPy", ORANGE, "^"),
        ("krausflow", "KrausFlow", TEAL, "o"),
    ]:
        y = np.median(mps_times(rows, key), axis=1) * 1e-6
        series(a, x, y, label, color, marker)
    a.set_yscale("log")
    a.set_yticks([2, 3, 5, 10, 20, 30], ["2", "3", "5", "10", "20", "30"])
    a.yaxis.set_minor_locator(NullLocator())
    a.set(xticks=x, xlim=(0.7, 8.3), ylim=(1.85, 33), xlabel="Qubits per tensor")
    fastest = x[np.argmin(np.median(mps_times(rows, "krausflow"), axis=1))]
    a.axvspan(fastest - 0.28, fastest + 0.28, color=TEAL, alpha=0.08, lw=0)
    f.legend(
        *a.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.691),
        ncol=3,
        fontsize=10.5,
    )
    b.axhline(1, xmax=0.75, color=MUTED, lw=1.2, ls="--")
    paired_ratio(b, rows, x, "direct", TEAL, "quimb", "o", -0.075, "quimb")
    paired_ratio(b, julia, x, "julia", INK, "ITensor", "s", 0.075, "ITensor")
    b.set(xlim=(0.65, 10.4), xticks=x, xlabel="Qubits per tensor")
    b.set_ylim(min(b.get_ylim()[0], 0.7), max(b.get_ylim()[1], 2.0))
    ticks = np.arange(0.75, b.get_ylim()[1] + 0.001, 0.25)
    b.set_yticks(ticks, [f"{t:g}×" for t in ticks])
    save(
        f,
        "quimb-blocks",
        "Left uses a log scale. Right compares paired sweeps within each host using the same buffers. Whiskers show quartiles. Grouping excluded.",
    )


if __name__ == "__main__":
    language()
    cost()
    general()
    sparse()
    itensor()
    itensor_blocks()
    quimb()
    quimb_groups()
