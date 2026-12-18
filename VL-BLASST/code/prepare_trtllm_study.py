# SPDX-License-Identifier: Apache-2.0
"""Export matched multimodal benchmark requests to TensorRT-LLM JSONL.

Reuse the project's seeded lmms-eval sampling or a prepared media manifest.
The JSONL is for timing; reference answers remain in the companion manifest.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random
import re
from typing import Iterable

PLACEHOLDERS = {
    "image": "<|vision_start|><|image_pad|><|vision_end|>",
    "video": "<|vision_start|><|video_pad|><|vision_end|>",
}
MEDIA_MARKER = re.compile(r"<(image|video)(?:\s+(\d+))?>", re.IGNORECASE)


def interleave(prompt, paths, modality):
    """Match the existing Qwen2.5-VL lmms-eval media placement."""
    markers = list(MEDIA_MARKER.finditer(prompt))
    placeholder = PLACEHOLDERS[modality]
    if not markers:
        return placeholder * len(paths) + prompt, list(paths)

    parts, ordered_paths, used = [], [], set()
    cursor = next_index = 0
    for marker in markers:
        parts.append(prompt[cursor:marker.start()])
        if marker.group(1).lower() != modality:
            raise ValueError("Mixed image/video requests require separate benchmarks")
        if marker.group(2):
            index = int(marker.group(2)) - 1
        else:
            while next_index in used:
                next_index += 1
            index = next_index
            next_index += 1
        if not 0 <= index < len(paths):
            raise ValueError(f"Media marker {marker.group(0)} has no corresponding file")
        used.add(index)
        parts.append(placeholder)
        ordered_paths.append(paths[index])
        cursor = marker.end()
    parts.append(prompt[cursor:])
    return "".join(parts), ordered_paths


def manifest_requests(source, count, seed):
    manifest = json.loads(source.read_text(encoding="utf-8"))
    samples = manifest["samples"]
    if not 1 <= count <= len(samples):
        raise ValueError(f"Requested {count} samples from a manifest of {len(samples)}")
    selected = Random(seed).sample(sorted(samples, key=lambda sample: sample["id"]), count)
    for sample in selected:
        modality = "video" if sample.get("video") else "image"
        path = sample.get(modality)
        if not path:
            raise ValueError(f"Sample {sample['id']} has no media")
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        prompt = sample.get("text_before", "") + PLACEHOLDERS[modality] + "\n" + sample["question"]
        yield dict(id=sample["id"], prompt=prompt, media_paths=[str(path)], modality=modality,
                   reference=sample.get("benchmark", {}).get("reference_answers",
                             sample.get("benchmark", {}).get("ground_truth")))


def lmms_requests(benchmark, count, seed, output):
    # Import only on this path, so an existing media manifest needs no lmms-eval dependency.
    from lmms_eval.tasks import TaskManager
    from PIL import Image
    from run_image_benchmarks import BENCHMARKS, sampled_task, mmmu_visuals

    name = BENCHMARKS[benchmark][0]
    config = {"task": name, "doc_to_visual": mmmu_visuals} if name == "mmmu_val" else name
    manager = TaskManager(model_name="qwen2_5_vl")
    prepared, indices, _ = sampled_task(name, config, manager, count, seed)
    split = prepared.config.test_split if prepared.has_test_docs() else prepared.config.validation_split
    media_root = output / "media"
    media_root.mkdir(parents=True, exist_ok=True)
    for source_index, doc in zip(indices, prepared.dataset[split]):
        images = prepared.doc_to_visual(doc) or []
        if not isinstance(images, list):
            images = [images]
        paths = []
        for media_index, image in enumerate(images):
            if not isinstance(image, Image.Image):
                raise ValueError(f"{benchmark} row {source_index} is not an image")
            path = media_root / f"{name}-{source_index}-{media_index}.png"
            image.convert("RGB").save(path, "PNG")
            paths.append(str(path.resolve()))
        prompt = prepared.doc_to_text(doc)
        prompt, paths = interleave(prompt, paths, "image")
        yield dict(id=f"{name}:{split}:{source_index}", prompt=prompt, media_paths=paths,
                   modality="image", reference=prepared.doc_to_target(doc))


def write_requests(requests: Iterable[dict], output: Path, tokens: int, source: str, seed: int):
    selected = list(requests)
    if not selected:
        raise ValueError("No multimodal benchmark requests")
    modalities = {item["modality"] for item in selected}
    if len(modalities) != 1:
        raise ValueError("Run images and videos in separate TensorRT-LLM benchmarks")
    if len({item["id"] for item in selected}) != len(selected):
        raise ValueError("Duplicate benchmark sample IDs")
    if not any(item["media_paths"] for item in selected):
        raise ValueError("The benchmark must contain visual prompts")
    output.mkdir(parents=True, exist_ok=True)
    records = [dict(task_id=index, prompt=item["prompt"],
                    media_paths=item["media_paths"], output_tokens=tokens)
               for index, item in enumerate(selected)]
    metadata = dict(schema="blasst-trtllm-manifest-v1", source=source, sample_seed=seed,
                    modality=selected[0]["modality"], output_tokens=tokens,
                    count=len(records), samples=selected)
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8")
    (output / "manifest.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Prepared {len(records)} {metadata['modality']} requests: {output / 'requests.jsonl'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--manifest", type=Path)
    sources.add_argument("--benchmark", choices=("MME", "MMMU", "MMBench", "GQA", "POPE",
                                                  "ScienceQA", "AI2D", "VizWiz", "OCRBench"))
    parser.add_argument("--sample-count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.sample_count < 1 or args.output_tokens < 2:
        parser.error("sample count must be positive and output tokens must be at least two")
    output = args.output_dir.expanduser().resolve()
    if args.manifest:
        requests = manifest_requests(args.manifest.expanduser(), args.sample_count, args.seed)
    else:
        requests = lmms_requests(args.benchmark, args.sample_count, args.seed, output)
    write_requests(requests, output, args.output_tokens, args.benchmark or str(args.manifest), args.seed)


if __name__ == "__main__":
    main()
