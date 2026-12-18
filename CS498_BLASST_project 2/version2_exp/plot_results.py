"""Plot speedup, accuracy, and skipped tiles from a summary.md. Needs matplotlib."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
OURS, RANDOM, TTFT, TPOT = "#257de0", "#f47230", "#00b894", "#6a4ce2"


def read_tables(path):
    """Return {section: [[task, number, ...], ...]}, keeping non-numeric cells as text."""
    tables, section = {}, None
    for line in path.read_text().splitlines():
        if line.startswith("## "):
            section = tables.setdefault(line[3:], [])
        elif line.startswith("|") and not line.startswith(("| Task", "|---")):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            section.append([number(cell) for cell in cells])
    return tables


def number(cell):
    try:
        return float(cell.rstrip("%×").replace(",", ""))
    except ValueError:
        return cell


def style(axis, names, title, subtitle):
    axis.set_yticks(range(len(names)), names)
    axis.invert_yaxis()
    axis.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=42)
    axis.text(0, 1.065, subtitle, transform=axis.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    axis.tick_params(length=0, labelsize=8.5, labelcolor=MUTED)
    for label in axis.get_yticklabels():
        label.set_color(INK)
        label.set_fontweight("bold" if label.get_text() in ("Pooled", "Mean") else "normal")
    axis.grid(axis="x", color=GRID, linewidth=.8)
    axis.set_axisbelow(True)
    axis.spines[:].set_visible(False)
    axis.axhline(len(names) - 1.5, color=GRID, linewidth=.8)


def legend(axis, columns):
    axis.legend(loc="lower left", bbox_to_anchor=(-.01, 1.0), ncols=columns, frameon=False, fontsize=8.5,
                labelcolor=INK, handlelength=1, handletextpad=.5, columnspacing=1.4, borderaxespad=0)


def paired_bars(axis, rows, ours, random, title, subtitle, limit, digits=0):
    for column, offset, color, label in ((ours, -.19, OURS, "Ours"), (random, .19, RANDOM, "Random, same budget")):
        values = [row[column] for row in rows]
        positions = [index + offset for index in range(len(rows))]
        axis.barh(positions, values, height=.34, color=color, label=label)
        for position, value in zip(positions, values):
            axis.text(value + limit * .01, position, f"{value:.{digits}f}", va="center", fontsize=7.5, color=INK,
                      bbox=dict(facecolor="white", edgecolor="none", pad=.6), zorder=4)
    style(axis, [row[0] for row in rows], title, subtitle)
    axis.set_xlim(0, limit)
    axis.xaxis.set_major_formatter("{x:.0f}%")
    legend(axis, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="summary.md written by summarize.py")
    parser.add_argument("--output", type=Path, help="output path without extension (default: figure beside the summary)")
    args = parser.parse_args()
    tables = read_tables(args.summary)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "pdf.fonttype": 42})
    figure, axes = plt.subplots(2, 2, figsize=(11, 9.6))

    speed, latency = axes[0, 0], tables["Latency"]
    for column, color, marker, label in ((5, TTFT, "o", "TTFT"), (8, TPOT, "s", "TPOT"), (11, INK, "D", "End to end")):
        speed.scatter([row[column] for row in latency], range(len(latency)), s=58, color=color, marker=marker,
                      edgecolors="white", linewidths=1.2, label=label, zorder=3)
    for index, row in enumerate(latency):
        speed.text(1.198, index, f"{row[11]:.3f}×", va="center", ha="right", fontsize=8.5, color=INK)
    speed.text(1.198, -.62, "End to end", va="center", ha="right", fontsize=7.5, color=MUTED)
    style(speed, [row[0] for row in latency], "Faster than BLASST, mostly in decode",
          "Median speedup over ModelOpt Triton BLASST (dashed line). 16 output tokens.")
    speed.set_xlim(.97, 1.2)
    speed.set_xticks([1, 1.05, 1.1, 1.15])
    speed.xaxis.set_major_formatter("{x:.2f}×")
    speed.axvline(1, color=MUTED, linewidth=1.5, dashes=(4, 2.7), zorder=2)
    legend(speed, 3)

    accuracy = axes[0, 1]
    paired_bars(accuracy, tables["Accuracy"], 4, 5, "Accuracy drops, similar to random",
                "Score as % of BLASST (dashed line). 30 prompts per task, so small gaps are noise.", 112, digits=1)
    accuracy.axvline(100, color=MUTED, linewidth=1.5, dashes=(4, 2.7))
    paired_bars(axes[1, 0], tables["Sparsity"], 3, 4, "Prefill: re-ordering skips the same for both",
                "% of 128×128 prefill tiles never computed.", 70)
    paired_bars(axes[1, 1], tables["Sparsity"], 7, 8, "Decode: guidance skips more whole tiles",
                "% of visual key tiles never computed, at a matched key budget.", 70)

    figure.tight_layout(h_pad=3, w_pad=3)
    output = args.output or args.summary.with_name("figure")
    for extension in (".png", ".pdf"):
        figure.savefig(output.with_name(output.name + extension), dpi=200, facecolor="white")
        print(f"Saved {output.with_name(output.name + extension)}")


if __name__ == "__main__":
    main()
