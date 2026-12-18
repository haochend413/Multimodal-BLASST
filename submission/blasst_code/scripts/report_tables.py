"""Print the report's tables from result JSON files. Standard library only, no GPU needed.

With no arguments it reads the recorded runs in results/.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

ORDER = ("MME", "MMMU", "MMBench", "POPE", "ScienceQA", "AI2D", "VizWiz", "OCRBench")
GRID = ("0.1", "0.3", "0.5", "0.7", "0.9")


def load(paths):
    """Merge the benchmarks of several files, in the report's order. Other tasks are left out."""
    merged = {}
    for path in paths:
        merged.update(json.loads(Path(path).read_text())["benchmarks"])
    return {name: merged[name] for name in ORDER if name in merged}


def percentile(values, percent):
    """Nearest rank, as in the runner."""
    values = sorted(values)
    return values[max(0, -(-len(values) * percent // 100) - 1)]


def sparsity(run):
    print("\nTable 1. Tiles skipped before their query-key product (%)")
    print(f"{'Task':<10} {'Prefill':>8} {'Decode':>8}   (random: prefill, decode)")
    rows = {name: {arm: row["arms"][arm]["counts"] for arm in ("guided", "random")} for name, row in run.items()}

    def rate(names, arm, key):
        total = sum(rows[name][arm].get(key, 0) for name in names)
        return 100 * sum(rows[name][arm].get(key + "_bypassed", 0) for name in names) / total if total else 0.

    for label, names in [(name, [name]) for name in rows] + [("Pooled", list(rows))]:
        cells = [rate(names, arm, key) for arm in ("guided", "random")
                 for key in ("triton_prefill_qk_tiles", "decode_visual_tiles")]
        print("{:<10} {:>8.2f} {:>8.2f}   ({:.2f}, {:.2f})".format(label, *cells))


def accuracy(runs):
    print(f"\nTable 2. Answer quality, mean of {len(runs)} run(s)")
    print(f"{'Task':<10} {'BLASST':>8} {'Ours':>8} {'Random':>8}")
    for name in runs[0]:
        cells = []
        for arm in ("baseline", "guided", "random"):
            score = mean(run[name]["arms"][arm]["score"] for run in runs)
            cells.append(f"{score:.0f}" if name == "MME" else f"{score if name == 'MMBench' else 100 * score:.1f}")
        print("{:<10} {:>8} {:>8} {:>8}".format(name, *cells))
    for arm, label in (("guided", "Ours"), ("random", "Random")):
        scores = [[row["arms"][arm]["percent_of_baseline"] for row in run.values()] for run in runs]
        if any(score is None for run in scores for score in run):
            print(f"{label}: BLASST scored 0 on a task, so there is no ratio")
            continue
        print(f"{label}: {mean(map(mean, scores)):.1f}% of BLASST, by run", [round(mean(run), 1) for run in scores])


def latency(run):
    print("\nTable 3 and appendix table. Latency in ms, p50 (p95). Speedup is the ratio of p50.")
    print(f"{'Task':<10} {'Len':>5}  {'Metric':<6} {'BLASST':>17} {'Ours':>17} {'Speedup':>8}")
    cases = {name: row["latency_cases"] for name, row in run.items()}
    cases["All"] = [case for rows in list(cases.values()) for case in rows]
    for name, rows in cases.items():
        length = percentile([case["prompt_tokens"] for case in rows], 50)
        for metric, key in (("TTFT", "first_token_seconds"), ("TPOT", "decode_seconds"),
                            ("Total", "generation_seconds")):
            p50, p95 = [], []
            for arm in ("baseline", "guided"):
                values = [1000 * case["results"][arm][key] /
                          (case["results"][arm]["generated_tokens"] - 1 if metric == "TPOT" else 1) for case in rows]
                p50.append(percentile(values, 50))
                p95.append(percentile(values, 95))
            print(f"{name:<10} {length:>5}  {metric:<6} {p50[0]:>8.2f} ({p95[0]:.2f}) {p50[1]:>8.2f} ({p95[1]:.2f}) "
                  f"{p50[0] / p50[1]:>7.3f}x")


def sweep(folder):
    def scores(prefill, decode, prompts):
        path = folder / f"p{prefill}-d{decode}-n{prompts}-modelopt.json"
        if not path.exists():
            return None
        cases = [case["results"] for case in json.loads(path.read_text())["cases"]]
        return [mean(case[arm]["rouge_l"] for case in cases)
                for arm in ("baseline", "combined_binary_random", "combined_binary")]

    print("\nTable 4. ROUGE-L on VizWiz-LF. Rows: prefill threshold. Columns: decode threshold.")
    print(f"{'':<12}" + "".join(f"{decode:>8}" for decode in GRID))
    gaps = []
    for prefill in GRID:
        row = [scores(prefill, decode, 20) for decode in GRID]
        gaps += [cell[2] - cell[1] for cell in row if cell]
        for index, label in enumerate(("BLASST", "Random", "Ours")):
            print(f"{prefill:<4}{label:<8}" + "".join(f"{cell[index]:>8.2f}" if cell else f"{'missing':>8}"
                                                     for cell in row))
    if gaps:
        print(f"Ours beats random in {sum(gap > 0 for gap in gaps)} of {len(gaps)} settings")
    if row := scores("0.9", "0.9", 200):
        print("200 prompts at (0.9, 0.9): BLASST {:.2f}, random {:.2f}, ours {:.2f}".format(*row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accuracy", nargs="+", type=Path, help="one JSON per seed. Sparsity uses the first")
    parser.add_argument("--latency", nargs="+", type=Path, help="JSON files to merge")
    parser.add_argument("--sweep", type=Path, help="folder of sweep JSON files")
    args = parser.parse_args()
    if not (args.accuracy or args.latency or args.sweep):
        results = Path(__file__).resolve().parent.parent / "results"
        args.accuracy = [results / f"accuracy/seed{seed}.json" for seed in (7, 8, 9)]
        args.latency = [results / "latency/latency.json", results / "latency/latency-extra.json"]
        args.sweep = results / "sweep"
    if args.accuracy:
        runs = [load([path]) for path in args.accuracy]
        sparsity(runs[0])
        accuracy(runs)
    if args.latency:
        latency(load(args.latency))
    if args.sweep:
        sweep(args.sweep)


if __name__ == "__main__":
    main()
