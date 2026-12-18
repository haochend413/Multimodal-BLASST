# SPDX-License-Identifier: Apache-2.0
"""Prepare a seeded LongBench V1 subset for the BLASST serving workload.

Writes an accuracy manifest and fixed-output timing requests in trtllm-bench
JSONL format. Only the dataset, prompt configuration and tokenizer are downloaded.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil
from statistics import mean, median
import urllib.request
import zipfile

DATASET = "zai-org/LongBench"
DATASET_REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
CONFIG_REVISION = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
MODEL_REVISION = "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"
DATA_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REVISION}/data.zip"
CONFIG_URL = f"https://raw.githubusercontent.com/THUDM/LongBench/{CONFIG_REVISION}/LongBench/config"
NO_CHAT_TASKS = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}
EXPECTED_V1_POPULATION = 4750
# Published Qwen3-30B-A3B-Instruct-2507 calibration for LongBench V1.
THRESHOLD_SCALE_FACTORS = {
    0: (0.0, 0.0), 10: (18.76, 0.32), 20: (44.37, 0.86),
    30: (104.97, 2.30), 40: (248.40, 6.17), 50: (587.18, 16.52),
    60: (1390.63, 44.26), 70: (3293.04, 118.62), 80: (7799.91, 317.99),
}


def download(url: str, path: Path) -> Path:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".partial")
        print(f"Downloading {url}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target)
        partial.replace(path)
    return path


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def rows(archive: zipfile.ZipFile, task: str):
    with archive.open(f"data/{task}.jsonl") as source:
        for line in source:
            row = json.loads(line)
            if row["dataset"] != task:
                raise ValueError(f"Unexpected dataset field in {task}: {row['dataset']}")
            yield row


def select_samples(archive: zipfile.ZipFile, tasks: list[str], count: int, seed: int):
    """Uniform sampling over all V1 test rows, independent of their file order."""
    population = sorted((task, row["_id"]) for task in tasks for row in rows(archive, task))
    if len(set(population)) != len(population):
        raise ValueError("LongBench contains duplicate task/sample IDs")
    if not 1 <= count <= len(population):
        raise ValueError(f"Sample count must be between 1 and {len(population)}")
    selected = random.Random(seed).sample(population, count)
    wanted = set(selected)
    records = {
        (task, row["_id"]): row
        for task in sorted({task for task, _ in selected})
        for row in rows(archive, task)
        if (task, row["_id"]) in wanted
    }
    return [records[key] for key in selected], len(population)


def prepare_requests(samples, prompts, caps, tokenizer, timing_tokens):
    manifest_samples, timing_requests = [], []
    for i, row in enumerate(samples):
        task = row["dataset"]
        prompt = prompts[task].format(**row)
        chat_wrapped = task not in NO_CHAT_TASKS
        if chat_wrapped:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
            )
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        manifest_samples.append(dict(
            task_id=i, id=row["_id"], task=task, language=row["language"],
            source_length=row["length"], prompt=prompt, prompt_tokens=len(tokens),
            chat_wrapped=chat_wrapped, reference_answers=row["answers"],
            all_classes=row["all_classes"], max_new_tokens=caps[task],
        ))
        timing_requests.append(dict(task_id=i, input_ids=tokens, output_tokens=timing_tokens))
    return manifest_samples, timing_requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--timing-output-tokens", type=int, default=6)
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "blasst" / "longbench-v1")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.sample_count < 1 or args.timing_output_tokens < 2:
        parser.error("sample count must be positive and timing needs at least two output tokens")
    cache = args.cache_dir.expanduser()
    data = download(DATA_URL, cache / DATASET_REVISION / "data.zip")
    prompt_file = download(f"{CONFIG_URL}/dataset2prompt.json", cache / CONFIG_REVISION / "dataset2prompt.json")
    cap_file = download(f"{CONFIG_URL}/dataset2maxlen.json", cache / CONFIG_REVISION / "dataset2maxlen.json")
    prompts = json.loads(prompt_file.read_text())
    caps = json.loads(cap_file.read_text())
    if set(prompts) != set(caps) or len(prompts) != 21:
        raise ValueError("Expected matching official configuration for 21 LongBench V1 tasks")
    with zipfile.ZipFile(data) as archive:
        samples, population = select_samples(archive, list(prompts), args.sample_count, args.seed)
    if population != EXPECTED_V1_POPULATION:
        raise ValueError(f"Expected {EXPECTED_V1_POPULATION} LongBench V1 rows, found {population}")

    from transformers import AutoTokenizer

    print(f"Loading tokenizer for {MODEL}@{MODEL_REVISION}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    prepared, requests = prepare_requests(samples, prompts, caps, tokenizer, args.timing_output_tokens)
    lengths = [sample["prompt_tokens"] for sample in prepared]
    manifest = dict(
        schema="blasst-longbench-manifest-v1", benchmark="LongBench V1",
        sources=dict(
            dataset=DATASET, dataset_revision=DATASET_REVISION, archive_sha256=sha256(data),
            prompt_config_revision=CONFIG_REVISION, prompt_config_sha256=sha256(prompt_file),
            max_new_tokens_config_sha256=sha256(cap_file),
        ),
        selection=dict(
            split="test", method="uniform without replacement across all 21 V1 datasets",
            seed=args.seed, population=population, count=len(prepared),
            per_task=dict(sorted(Counter(sample["task"] for sample in prepared).items())),
        ),
        protocol=dict(
            model=MODEL, tokenizer_revision=MODEL_REVISION, framework="TensorRT-LLM",
            paper_gpu=["H200", "B200"], paper_gpu_count=1,
            paper_mean_input_tokens=10000, paper_mean_output_tokens=6,
            concurrency=64, max_batch_size=64, max_num_tokens=100000,
            kv_cache_free_gpu_memory_fraction=0.8,
            effective_max_concurrent_requests=min(64, len(prepared)),
            streaming=True, warmup=0, temperature=0.0, do_sample=False,
            target_sparsities=[percent / 100 for percent in THRESHOLD_SCALE_FACTORS],
            threshold_scale_factors={
                str(percent): dict(prefill=prefill, decode=decode)
                for percent, (prefill, decode) in THRESHOLD_SCALE_FACTORS.items()
            },
            prompt_template="official LongBench V1, with model chat wrapping except no-chat tasks",
            accuracy_output_limits="per-task official max_new_tokens; stop at EOS",
            timing_output_tokens=args.timing_output_tokens,
            timing_output_protocol="fixed length pilot approximating the paper's mean; use actual generation lengths after accuracy evaluation for faithful replay",
            modality="text",
        ),
        prompt_tokens=dict(min=min(lengths), mean=mean(lengths), median=median(lengths),
                           max=max(lengths), total=sum(lengths)),
        samples=prepared,
    )
    output = args.output_dir.expanduser()
    output.mkdir(parents=True, exist_ok=True)
    for name, content in (
        ("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"),
        ("requests.jsonl", "".join(json.dumps(request, separators=(",", ":")) + "\n" for request in requests)),
    ):
        path = output / name
        partial = path.with_suffix(path.suffix + ".partial")
        partial.write_text(content, encoding="utf-8")
        partial.replace(path)
    configs = output / "configs"
    configs.mkdir(exist_ok=True)
    for percent, (prefill, decode) in THRESHOLD_SCALE_FACTORS.items():
        config = "kv_cache_config:\n  free_gpu_memory_fraction: 0.8\n"
        if percent:
            config += (
                "sparse_attention_config:\n  algorithm: skip_softmax\n"
                f"  threshold_scale_factor:\n    prefill: {prefill}\n    decode: {decode}\n"
            )
        name = f"blasst-{percent}.yaml" if percent else "dense.yaml"
        (configs / name).write_text(config, encoding="utf-8")
    print(f"Prepared {len(prepared)}/{population} samples in {output}")
    print(f"Prompt tokens: min={min(lengths)}, mean={mean(lengths):.1f}, median={median(lengths):.1f}, max={max(lengths)}")
    print(f"Fixed timing output length: {args.timing_output_tokens} tokens per request")


if __name__ == "__main__":
    main()
