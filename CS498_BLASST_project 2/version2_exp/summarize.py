"""Print version 2 result tables as Markdown and save them as summary.md."""
import argparse
import json
from pathlib import Path

ORDER = ("MME", "MMMU", "MMBench", "GQA", "POPE", "AI2D", "OCRBench", "VizWiz-LF")
GIB = 2 ** 30


def median(values):
    """Match the runner's nearest-rank p50 instead of averaging the middle pair."""
    values = sorted(values)
    return values[(len(values) + 1) // 2 - 1]


def vizwiz_lf(report):
    """Put attention_study's per-question report into the image runner's layout."""
    arms = {}
    for arm, variant in (("baseline", "baseline"), ("guided", "combined_binary"), ("random", "combined_binary_random")):
        results = [case["results"][variant] for case in report["cases"]]
        counts = {}
        for result in results:
            for key, value in result.items():
                if isinstance(value, int):
                    counts[key] = counts.get(key, 0) + value
        if arm != "baseline":
            counts["gateable_rows"] = counts["visual_query_tokens_gateable"]
            counts["dropped_rows"] = counts["visual_query_tokens"] - counts["visual_query_tokens_selected"]
        arms[arm] = dict(counts=counts, score=sum(result["rouge_l"] for result in results) / len(results))
    baseline = arms["baseline"]["score"]
    for row in arms.values():
        row["percent_of_baseline"] = 100 * row["score"] / baseline if baseline else None
    return dict(arms=arms, latency_cases=[case["latency"] for case in report["cases"]])


def table(title, header, rows, note):
    lines = [f"## {title}", "", "| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([*lines, "", note, ""])


def rate(counts, part, whole):
    total = sum(row.get(whole, 0) for row in counts)
    return f"{sum(row.get(part, 0) for row in counts) / total:.2%}" if total else "n/a"


def sparsity(label, arms):
    guided, random = ([row[arm]["counts"] for row in arms] for arm in ("guided", "random"))
    tiles = ("triton_prefill_qk_tiles_bypassed", "triton_prefill_qk_tiles")
    keys = ("decode_visual_keys_bypassed", "decode_visual_keys")
    blocks = ("decode_visual_tiles_bypassed", "decode_visual_tiles")
    return [label, rate(guided, "dropped_rows", "gateable_rows"), rate(guided, "vv_pairs_bypassed", "vv_pairs"),
            rate(guided, *tiles), rate(random, *tiles), rate(guided, *keys), rate(random, *keys),
            rate(guided, *blocks), rate(random, *blocks)]


def series(cases, arm, field):
    return [case["results"][arm][field] for case in cases]


def latency(label, cases):
    row = [label, str(len(cases)), f"{median(case['prompt_tokens'] for case in cases):.0f}"]
    tpot = {arm: [r["decode_seconds"] / (r["generated_tokens"] - 1) for r in (c["results"][arm] for c in cases)]
            for arm in ("baseline", "guided")}
    for field in ("first_token_seconds", None, "generation_seconds"):
        base, ours = (tpot[arm] if field is None else series(cases, arm, field) for arm in ("baseline", "guided"))
        row += [f"{median(base) * 1e3:.2f}", f"{median(ours) * 1e3:.2f}", f"{median(base) / median(ours):.3f}×"]
    totals = zip(series(cases, "baseline", "generation_seconds"), series(cases, "guided", "generation_seconds"))
    return row + [f"{sum(ours < base for base, ours in totals)}/{len(cases)}"]


def throughput(label, cases):
    row = [label]
    for arm in ("baseline", "guided"):
        tokens = series(cases, arm, "generated_tokens")
        row += [f"{sum(case['prompt_tokens'] for case in cases) / sum(series(cases, arm, 'first_token_seconds')):,.0f}",
                f"{(sum(tokens) - len(tokens)) / sum(series(cases, arm, 'decode_seconds')):.2f}",
                f"{sum(tokens) / sum(series(cases, arm, 'generation_seconds')):.2f}"]
    return row


def memory(label, cases):
    if not all("peak_memory_bytes" in case["results"][arm] for case in cases for arm in ("baseline", "guided")):
        return [label] + ["n/a"] * 4
    return [label] + [f"{max(series(cases, arm, field)) / scale:.{digits}f}"
                      for field, scale, digits in (("peak_memory_bytes", GIB, 3), ("generation_memory_bytes", 2 ** 20, 1))
                      for arm in ("baseline", "guided")]


def accuracy(label, arms):
    cells = [label]
    cells += [f"{arms[arm]['score']:.4g}" for arm in ("baseline", "guided", "random")]
    for arm in ("guided", "random"):
        percent = arms[arm]["percent_of_baseline"]
        cells.append("n/a" if percent is None else f"{percent:.1f}%")
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="folder with one JSON report per benchmark")
    folder = parser.parse_args().results
    rows = {}
    for path in sorted(folder.glob("*.json")):
        report = json.loads(path.read_text())
        rows.update(report["benchmarks"] if "benchmarks" in report else {"VizWiz-LF": vizwiz_lf(report)})
    names = sorted(rows, key=lambda name: (ORDER.index(name) if name in ORDER else len(ORDER), name))
    if not names:
        parser.error(f"no finished benchmarks in {folder}")
    missing = [name for name in ORDER if name not in rows]
    arms = [rows[name]["arms"] for name in names]
    cases = {name: rows[name]["latency_cases"] for name in names}
    pooled = [case for name in names for case in cases[name]]

    quality = [accuracy(name, rows[name]["arms"]) for name in names]
    ratios = [[row[arm]["percent_of_baseline"] for row in arms] for arm in ("guided", "random")]
    if all(value is not None for values in ratios for value in values):
        quality.append(["Mean", "", "", "", *(f"{sum(values) / len(values):.1f}%" for values in ratios)])
    sections = [
        "# Version 2 results\n",
        f"Finished: {', '.join(names)}." + (f" Missing: {', '.join(missing)}." if missing else "") + "\n",
        table("Sparsity", ("Task", "Prefill rows gated", "V→V pairs masked", "Prefill QK tiles skipped", "(random)",
                           "Decode keys skipped", "(random)", "Decode tiles skipped", "(random)"),
              [sparsity(name, [rows[name]["arms"]]) for name in names] + [sparsity("Pooled", arms)],
              "Work skipped before QK is computed. Prefill tiles count all causal tiles. Decode counts visible visual keys."),
        table("Latency", ("Task", "Prompts", "Median tokens", "TTFT BLASST (ms)", "TTFT ours", "Speedup",
                          "TPOT BLASST (ms)", "TPOT ours", "Speedup", "Full BLASST (ms)", "Full ours", "Speedup", "Wins"),
              [latency(name, cases[name]) for name in names] + [latency("Pooled", pooled)],
              "Medians. Full is prefill plus 16 output tokens. Wins counts prompts where ours is faster end to end."),
        table("Throughput (tokens/s)", ("Task", "BLASST prompt", "BLASST decode", "BLASST output",
                                        "Ours prompt", "Ours decode", "Ours output"),
              [throughput(name, cases[name]) for name in names] + [throughput("Pooled", pooled)],
              "Prompt is prompt tokens / TTFT. Output is generated tokens / total time. Batch size one."),
        table("Peak GPU memory", ("Task", "BLASST total (GiB)", "Ours total (GiB)", "BLASST generation (MiB)",
                                  "Ours generation (MiB)"),
              [memory(name, cases[name]) for name in names] + [memory("Pooled", pooled)],
              "Largest value over prompts, from PyTorch's allocator. Total includes weights. Generation excludes them."),
        table("Accuracy", ("Task", "BLASST", "Ours", "Random", "Ours % of BLASST", "Random % of BLASST"), quality,
              "Native task scores. MME is perception plus cognition. VizWiz-LF is ROUGE-L. Random matches our visual row and key budgets."),
    ]
    text = "\n".join(sections)
    print(text)
    (folder / "summary.md").write_text(text)
    print(f"Saved {folder / 'summary.md'}")


if __name__ == "__main__":
    main()
