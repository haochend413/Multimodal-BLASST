# SPDX-License-Identifier: Apache-2.0
"""Prepared long-context image benchmarks (MMLongBench and MileBench).

The prepare_*_study.py scripts use the first half of this file to write
samples.jsonl and manifest.json. run_image_benchmarks.py uses the second half to
load them as lmms-eval tasks. Scores follow each benchmark's official rules.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path, PurePosixPath
from random import Random
import re
import shutil
from statistics import median
import string
import tarfile

from answer_benchmarks import rouge_l

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
# The benchmark runner loads the model with the same image limits.
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 1280 * 28 * 28
# The Triton guided kernel stores at most 64 tiles of 128 positions.
MAX_POSITIONS = 8192
DEFAULT_ROOT = Path.home() / "blasst-data"
IMAGE = "<image>"
# lmms-eval replaces these markers with the sample's images, in order.
MARKER = re.compile(r"<(image|video)(?:\s+(\d+))?>", re.IGNORECASE)

# Name → (lmms-eval task name, headline metric), like run_image_benchmarks.BENCHMARKS.
PREPARED_BENCHMARKS = {
    "MMLongBench": ("blasst_mmlongbench", "mmlongbench_score,none"),
    "MileBench": ("blasst_milebench", "milebench_score,none"),
}


# ---------------------------------------------------------------- preparation

def add_prepare_arguments(parser, name):
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT / name.lower(),
                        help="holds downloads/, the unpacked files and the prepared samples")
    parser.add_argument("--download", action="store_true", help="fetch missing archives from Hugging Face")
    parser.add_argument("--per-subtask", type=int, default=20, help="most samples to keep from each subtask")
    parser.add_argument("--candidates", type=int, default=60, help="random samples to measure in each subtask")
    parser.add_argument("--max-new-tokens", type=int, default=128,
                        help="generation limit, also reserved when filtering by prompt length")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model", default=MODEL, help="tokenizer used to measure prompts")


def check_prepare_arguments(parser, args):
    if not 1 <= args.per_subtask <= args.candidates:
        parser.error("--per-subtask must be positive and no larger than --candidates")
    if not 1 <= args.max_new_tokens < MAX_POSITIONS:
        parser.error(f"--max-new-tokens must be from 1 to {MAX_POSITIONS - 1}")
    args.data_root = args.data_root.expanduser().resolve()


def get_archive(root, repo, revision, name, download):
    path = root / "downloads" / name
    if path.is_file():
        return path
    if not download:
        raise FileNotFoundError(f"Missing {path}; pass --download or fetch it first")
    from huggingface_hub import hf_hub_download

    print(f"Downloading {repo}/{name}", flush=True)
    return Path(hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=path.parent))


def unpack(archive, root, wanted):
    """Write the regular files whose normalized path satisfies wanted(); return their paths."""
    root = root.resolve()
    written = []
    print(f"Reading {archive.name}", flush=True)
    with tarfile.open(archive, "r|gz") as bundle:
        for member in bundle:
            name = str(PurePosixPath(member.name))
            if not member.isfile() or not wanted(name):
                continue
            target = (root / name).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Archive path leaves the data folder: {member.name}")
            if not target.is_file() or target.stat().st_size != member.size:
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_name(target.name + ".partial")
                with bundle.extractfile(member) as source, partial.open("wb") as output:
                    shutil.copyfileobj(source, output)
                partial.replace(target)
            written.append(name)
    return written


def pick_candidates(rows, count, seed, subtask):
    """Seeded random rows, independent of how many are kept later."""
    return Random(f"{seed}:{subtask}").sample(rows, min(count, len(rows)))


def image_tokens(path):
    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    with Image.open(path) as image:
        width, height = image.size
    height, width = smart_resize(height, width, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    return height * width // (28 * 28)


def count_prompt_tokens(prompt, image_paths, tokenizer):
    """Length after the chat template and image expansion the runner applies."""
    body = prompt.replace(IMAGE, "<|vision_start|><|image_pad|><|vision_end|>")
    text = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n")
    visual = sum(map(image_tokens, image_paths))
    return len(tokenizer.encode(text, add_special_tokens=False)) - len(image_paths) + visual, visual


def write_study(root, name, candidates, args, source):
    """Drop prompts the kernel cannot hold, balance subtasks and write the study.

    Each candidate has subtask, source_id, prompt, images, metric, answer and choices.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    limit = MAX_POSITIONS - args.max_new_tokens + 1
    kept = defaultdict(list)
    report = defaultdict(Counter)
    lengths = defaultdict(list)
    for sample in candidates:
        subtask = sample["subtask"]
        counts = report[subtask]
        counts["measured"] += 1
        markers = [match.group(0) for match in MARKER.finditer(sample["prompt"])]
        if not markers or markers != [IMAGE] * len(sample["images"]):
            counts["excluded_bad_image_markers"] += 1
            continue
        paths = [root / image for image in sample["images"]]
        if not all(path.is_file() for path in paths):
            counts["excluded_missing_image"] += 1
            continue
        try:
            total, visual = count_prompt_tokens(sample["prompt"], paths, tokenizer)
        except (OSError, ValueError) as error:
            print(f"Skipping {subtask}/{sample['source_id']}: {error}")
            counts["excluded_unreadable_image"] += 1
            continue
        lengths[subtask].append(total)
        if total > limit:
            counts["excluded_too_long"] += 1
            continue
        counts["fits"] += 1
        if len(kept[subtask]) < args.per_subtask:
            kept[subtask].append(dict(sample, answer=json.dumps(sample["answer"]),
                                      choices=json.dumps(sample.get("choices") or []),
                                      prompt_tokens=total, visual_tokens=visual))
    print(f"{'Subtask':32s} measured  fits  kept  median tokens")
    for subtask, counts in sorted(report.items()):
        middle = f"{median(lengths[subtask]):.0f}" if lengths[subtask] else "—"
        print(f"{subtask:32s} {counts['measured']:8d} {counts['fits']:5d} {len(kept[subtask]):5d}  {middle}"
              + (f"  ({counts['excluded_missing_image']} missing images)" if counts["excluded_missing_image"] else ""))
    # Alternate subtasks, so the runner's --limit N keeps a balanced prefix.
    samples = [kept[subtask][index] for index in range(args.per_subtask)
               for subtask in sorted(kept) if index < len(kept[subtask])]
    if not samples:
        raise RuntimeError(f"No {name} prompt fits in {limit} tokens; see the table above")
    content = "".join(json.dumps(sample, ensure_ascii=False) + "\n" for sample in samples)
    manifest = dict(
        schema="blasst-long-vlm-v1", benchmark=name, source=source, model=args.model, seed=args.seed,
        max_new_tokens=args.max_new_tokens, max_prompt_tokens=limit, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
        samples_sha256=sha256(content.encode()).hexdigest(), count=len(samples),
        subtasks={subtask: dict(counts, kept=len(kept[subtask]),
                                median_prompt_tokens=median(lengths[subtask]) if lengths[subtask] else None)
                  for subtask, counts in sorted(report.items())},
    )
    for filename, text in (("samples.jsonl", content), ("manifest.json", json.dumps(manifest, indent=2) + "\n")):
        partial = root / (filename + ".partial")
        partial.write_text(text, encoding="utf-8")
        partial.replace(root / filename)
    totals = [sample["prompt_tokens"] for sample in samples]
    share = sum(sample["visual_tokens"] for sample in samples) / sum(totals)
    print(f"Prepared {len(samples)} {name} prompts in {root}: {min(totals)}–{max(totals)} tokens, "
          f"median {median(totals):.0f}, {share:.0%} visual")


# -------------------------------------------------------------------- scoring

def _normalize(text):
    text = "".join(char for char in str(text).lower() if char not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def _after_prefix(prediction, prefix):
    match = re.search(f"{prefix}(.*)", prediction, re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else prediction.strip()


def _substring_match(prediction, answers):
    answers = answers if isinstance(answers, list) else [answers]
    flat = [item for answer in answers for item in (answer if isinstance(answer, list) else [answer])]
    return float(any(_normalize(answer) in _normalize(prediction) for answer in flat))


def _class_match(prediction, answer):
    prediction = " ".join(prediction.split())
    match = re.search(r"label:\s*(\d+)", prediction, re.IGNORECASE)
    numbers = [match.group(1)] if match else re.findall(r"\b\d+\b", prediction)
    return float(bool(numbers) and int(numbers[-1]) == int(answer))


def _token_f1(prediction, answer):
    prediction, answer = _normalize(prediction).split(), _normalize(answer).split()
    same = sum((Counter(prediction) & Counter(answer)).values())
    return 2 * same / (len(prediction) + len(answer)) if same else 0.0


def _clean_document_answer(text):
    text = str(text).lower().strip().replace(",", "")
    for suffix in ("kg", "meters", "acres", "minutes", "miles", "mile", "feet", "million", "thousand", "billion",
                   "mm", "m"):
        text = text.removesuffix(suffix).strip()
    text = re.sub(r"^['\"]|['\"]$", "", text).strip()
    for symbol in "$£%":
        text = text.strip(symbol).strip()
    return text


EXACT_DOCUMENT_ANSWER = re.compile("|".join((
    r"https://", r".*\.(py|ipynb)$", r"^page", r"^\d+(-\d+|\s\d+)?$", r"(a\.m\.|p\.m\.)",
    r"^\d{4}[-/\s]\d{1,2}[-/\s]\d{1,2}$", r"^\d{1,2}[-/\s]\d{1,2}[-/\s]\d{2,4}$", r"^\d{4}[-/\s]\d{1,2}$",
    r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$",
)))


def _document_score(prediction, answer, kind):
    """MMLongBench's rule-based DocQA score."""
    if kind in ("Integer", "Float"):
        expected = float(_clean_document_answer(answer))
        found = [float(match[0]) for match in
                 re.findall(r"(-?\d+(\.\d*)?|-?\.\d+)", _clean_document_answer(prediction))]
        found = [number for number in found if isfinite(number)]
        if kind == "Integer":
            return float(expected in found)
        return float(any(isclose(scale * expected, number, rel_tol=0.01)
                         for scale in (0.01, 1, 100) for number in found))
    if kind in ("String", "None"):
        answer = str(answer)
        return float(answer in prediction) if EXACT_DOCUMENT_ANSWER.search(answer) else _token_f1(prediction, answer)
    if kind != "List":
        raise ValueError(f"Unknown DocQA answer format: {kind}")
    items = json.loads(answer) if isinstance(answer, str) else answer
    words, parts = [], []
    for item in items:
        if isinstance(item, (int, float)):
            parts.append((item, "Integer" if isinstance(item, int) else "Float"))
            continue
        try:
            number = float(_clean_document_answer(item))
            item_kind = "Integer" if isfinite(number) and number == int(number) and "%" not in item else "Float"
        except ValueError:
            item_kind = "String"
        if item_kind == "String" and not EXACT_DOCUMENT_ANSWER.search(item):
            words.append(item)
        else:
            parts.append((item, item_kind))
    if words:
        parts.insert(0, (" ".join(words), "String"))
    return sum(_document_score(prediction, *part) for part in parts) / len(parts)


def _mile_clean(text):
    """MileBench's answer normalization."""
    text = str(text).replace("\n", " ").replace("\t", " ").strip()
    comma_number = re.search(r"(\d)(\,)(\d)", text) is not None
    original = text
    for mark in ';/[]"{}()=+\\_-><@`,?!':
        attached = mark + " " in original or " " + mark in original or comma_number
        text = text.replace(mark, "" if attached else " ")
    text = re.sub(r"(?!<=\d)(\.)(?!\d)", "", text)
    return text.strip("'").strip('"').strip().lower()


def _mile_choice(prediction, answer, choices):
    """Official order: "A option", then the option text, then a bare letter."""
    prediction = _mile_clean(prediction)
    choices = [_mile_clean(choice) for choice in choices]
    letters = [chr(65 + index) if index < 26 else "A" + chr(39 + index) for index in range(len(choices))]
    correct = choices.index(_mile_clean(answer))
    if not prediction:
        return float(letters[correct] == "C")
    labelled = [_mile_clean(f"{letter} {choice}") for letter, choice in zip(letters, choices)]
    match = re.search("|".join(map(re.escape, labelled)), prediction)
    if match:
        return float(match.group(0)[0].upper() == letters[correct])
    squeezed = [choice.replace(" ", "") for choice in choices]
    match = re.search("|".join(map(re.escape, squeezed)), prediction.replace(" ", ""))
    if match:
        return float(squeezed.index(match.group(0)) == correct)
    if prediction.upper() in letters:
        return float(prediction.upper() == letters[correct])
    return float("".join(char.upper() for char in prediction if char.upper() in letters) == letters[correct])


def score_answer(metric, prediction, answer, choices=()):
    """Score one response from 0 to 1."""
    if metric == "substring":
        return _substring_match(prediction, answer)
    if metric == "class":
        return max(_class_match(prediction, answer), _class_match(_after_prefix(prediction, "label:"), answer))
    if metric.startswith("document:"):
        return _document_score(_after_prefix(prediction, "Answer:"), answer, metric.split(":", 1)[1])
    if metric == "mile-needle":
        return float(_mile_clean(answer) in _mile_clean(prediction).split())
    if metric == "mile-contains":
        return float(_mile_clean(answer) in _mile_clean(prediction))
    if metric == "mile-rouge-l":
        return rouge_l(_mile_clean(prediction), [_mile_clean(answer)]) / 100
    if metric == "mile-choice":
        return _mile_choice(prediction, answer, choices)
    raise ValueError(f"Unknown metric: {metric}")


def mean_over_subtasks(items):
    scores = defaultdict(list)
    for item in items:
        scores[item["subtask"]].append(item["score"])
    return sum(sum(values) / len(values) for values in scores.values()) / len(scores)


# ------------------------------------------------------------- benchmark runs

def load_manifest(name, data_root):
    """Read the prepared study and check that its samples are intact."""
    root = Path(data_root).expanduser().resolve() / name.lower()
    script = f"code/prepare_{name.lower()}_study.py"
    if not (root / "manifest.json").is_file() or not (root / "samples.jsonl").is_file():
        raise FileNotFoundError(f"{name} is not prepared in {root}; run python {script} --download")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if sha256((root / "samples.jsonl").read_bytes()).hexdigest() != manifest["samples_sha256"]:
        raise ValueError(f"{root / 'samples.jsonl'} does not match its manifest; rerun {script}")
    if (manifest["min_pixels"], manifest["max_pixels"]) != (MIN_PIXELS, MAX_PIXELS):
        raise ValueError(f"{name} was measured with different image limits; rerun {script}")
    return root, manifest


def lmms_task_config(name, data_root):
    """A fresh lmms-eval config; lmms-eval removes keys from the dict it receives."""
    root, manifest = load_manifest(name, data_root)
    task, headline = PREPARED_BENCHMARKS[name]
    metric = headline.split(",")[0]

    def visuals(doc):
        from PIL import Image

        images = []
        for path in doc["images"]:
            with Image.open(root / path) as image:
                images.append(image.convert("RGB"))
        return images

    def prompt(doc):
        return doc["prompt"]

    def process(doc, results):
        score = score_answer(doc["metric"], results[0], json.loads(doc["answer"]), json.loads(doc["choices"]))
        return {metric: dict(score=score, subtask=doc["subtask"])}

    return dict(
        task=task, dataset_path="json", dataset_kwargs=dict(data_files=str(root / "samples.jsonl")),
        test_split="train", output_type="generate_until", doc_to_visual=visuals, doc_to_text=prompt,
        doc_to_target="answer", process_results=process,
        generation_kwargs=dict(max_new_tokens=manifest["max_new_tokens"], temperature=0, do_sample=False),
        metric_list=[dict(metric=metric, aggregation=mean_over_subtasks, higher_is_better=True)],
        metadata=dict(version=0.0),
    )


def keep_first(prepared, limit):
    """Apply --limit to a loaded task. Prepared samples alternate between subtasks."""
    split = prepared.config.test_split
    for views in (prepared.dataset, prepared.dataset_no_image):
        if limit is not None and len(views[split]) > limit:
            views[split] = views[split].select(range(limit))
    return prepared


def sample_summary(prepared, manifest):
    docs = prepared.eval_docs_no_media
    return dict(subtask_counts=dict(sorted(Counter(docs["subtask"]).items())),
                prompt_tokens_median=median(docs["prompt_tokens"]),
                visual_token_share=sum(docs["visual_tokens"]) / sum(docs["prompt_tokens"]),
                prepared={key: manifest[key]
                          for key in ("source", "samples_sha256", "max_prompt_tokens", "subtasks")})
