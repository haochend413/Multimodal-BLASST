# SPDX-License-Identifier: Apache-2.0
"""Prepare MMLongBench prompts for run_image_benchmarks.py.

Uses the official prompts and nominal 8K-token files. Prompts over the guided
kernel's 8,192-position limit are excluded and counted in manifest.json.
"""
from __future__ import annotations

import argparse
import json
from random import Random

from long_vlm_tasks import (
    IMAGE, add_prepare_arguments, check_prepare_arguments, get_archive, pick_candidates, unpack, write_study,
)

REPO = "ZhaoweiWang/MMLongBench"
REVISION = "746b5c42518390e5c3b71d168d0dc49c78824142"
TEXT_ARCHIVE = "0_mmlb_data.tar.gz"
CATEGORIES = {
    "vrag": ("1_vrag_image.tar.gz", {
        "infoseek": "vrag/infoseek_K8_dep3.jsonl", "viquae": "vrag/viquae_K8_dep6.jsonl"}),
    "icl": ("3_icl_image.tar.gz", {
        name: f"ICL/{name}_K8.json" for name in ("cars196", "food101", "inat2021", "sun397")}),
    "docqa": ("5_docqa_image.tar.gz", {
        name: f"documentQA/{name}_K8.jsonl" for name in ("longdocurl", "mmlongdoc", "slidevqa")}),
}


def vrag_sample(row):
    context = "\n\n".join(f"Document (Title: {item['title']}): {item['text']}" for item in row["ctxs"])
    prompt = ("Use the given documents to write a concise and short answer to the question about the entity shown "
              "in the image. Write your answer in the following format:\nAnswer: [answer]\n\n"
              f"{context}\n\nQuestion: {IMAGE}{row['question']}\nAnswer:")
    return dict(source_id=str(row["id"]), prompt=prompt, images=[row["image"]], metric="substring",
                answer=row["answer"])


def icl_sample(index, domain, example, exemplars, rng):
    rounds = [rng.sample(items, len(items)) for items in rng.choice(exemplars)]
    shown = [item for items in rounds for item in items]
    context = "\n\n".join(f"{IMAGE}\nlabel: {item['id']}" for item in shown)
    prompt = ("You need to recognize entities in images. Use the provided mapping from the image to label to assign "
              "a label to the test image. Only output \"label: {label}\" and nothing else.\n\nTraining examples:\n"
              f"{context}\n\nNow classify this image: {IMAGE}\nlabel:")
    return dict(source_id=f"{domain}:{index}", prompt=prompt,
                images=[item["image"] for item in shown] + [example["image"]], metric="class", answer=example["answer"])


def docqa_sample(row):
    context = "\n\n".join(f"Document {path.split('/')[-2]:.15}: {IMAGE}" for path in row["page_list"])
    prompt = ("You are given a document with text and images, and a question. Answer the question as concisely as "
              "you can, using a single phrase or sentence if possible. If the question cannot be answered based on "
              "the information in the article, write 'Not answerable.' Write your answer in the following format:\n"
              f"Answer: [answer]\n\n{context}\n\nQuestion: Based on Document {row['doc_name']:.15}, answer the "
              f"following question. {row['question']}\nAnswer:")
    return dict(source_id=str(row.get("id", row["doc_name"])), prompt=prompt, images=list(row["page_list"]),
                metric=f"document:{row['answer_format']}", answer=row["answer"])


def load_candidates(path, category, name, count, seed):
    if category == "icl":
        data = json.loads(path.read_text(encoding="utf-8"))
        examples = [(index, domain, example) for domain, group in data.items()
                    for index, example in enumerate(group["test_example"])]
        rng = Random(f"{seed}:{name}:exemplars")
        samples = [icl_sample(index, domain, example, data[domain]["exemplar_list"], rng)
                   for index, domain, example in pick_candidates(examples, count, seed, name)]
    else:
        with path.open(encoding="utf-8") as source:
            rows = [json.loads(line) for line in source if line.strip()]
        build = vrag_sample if category == "vrag" else docqa_sample
        samples = [build(row) for row in pick_candidates(rows, count, seed, name)]
    return [dict(sample, subtask=f"{category}/{name}",
                 images=[f"mmlb_image/{image}" for image in sample["images"]]) for sample in samples]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_prepare_arguments(parser, "MMLongBench")
    parser.add_argument("--categories", nargs="+", choices=tuple(CATEGORIES), default=["vrag", "icl"],
                        help="docqa adds a 14 GB image archive (default: vrag icl)")
    args = parser.parse_args()
    check_prepare_arguments(parser, args)
    root = args.data_root
    categories = list(dict.fromkeys(args.categories))

    # Unpack every category's questions at once, so adding one later skips this 10 GB archive.
    files = {f"mmlb_data/{path}" for _, paths in CATEGORIES.values() for path in paths.values()}
    if not all((root / path).is_file() for path in files):
        unpack(get_archive(root, REPO, REVISION, TEXT_ARCHIVE, args.download), root, files.__contains__)
        if absent := sorted(path for path in files if not (root / path).is_file()):
            raise RuntimeError(f"{TEXT_ARCHIVE} does not contain {', '.join(absent)}")

    candidates = []
    for category in categories:
        archive, paths = CATEGORIES[category]
        samples = [sample for name, path in paths.items()
                   for sample in load_candidates(root / "mmlb_data" / path, category, name, args.candidates, args.seed)]
        images = {image for sample in samples for image in sample["images"]}
        if not all((root / image).is_file() for image in images):
            unpack(get_archive(root, REPO, REVISION, archive, args.download), root, images.__contains__)
        candidates.extend(samples)
    write_study(root, "MMLongBench", candidates, args,
                dict(repo=REPO, revision=REVISION, length="K8", categories=categories))


if __name__ == "__main__":
    main()
