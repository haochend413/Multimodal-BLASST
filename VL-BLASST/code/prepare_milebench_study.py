# SPDX-License-Identifier: Apache-2.0
"""Prepare MileBench prompts for run_image_benchmarks.py.

Uses the official instructions, choice lists and separate images. MileBench cuts
long prompts; here they are excluded and counted in manifest.json instead.
"""
from __future__ import annotations

import argparse
import json
import re

from long_vlm_tasks import (
    IMAGE, add_prepare_arguments, check_prepare_arguments, get_archive, pick_candidates, unpack, write_study,
)

REPO = "FreedomIntelligence/MileBench"
REVISION = "53c7a58051ef88bacf76541d91f03f5ba2d71e7d"
PLACEHOLDER = re.compile(r"\{(?:image|table)#(\d+)\}")


def is_annotation(path):
    """Match <Task>/<Task>.json, leaving out the -adv and combined-image variants."""
    parts = path.split("/")
    return len(parts) == 2 and parts[1] == parts[0] + ".json"


def mile_sample(task, meta, row):
    """Return one sample, or None when its placeholders do not list the images in order."""
    instance = row["task_instance"]
    context, images, choices = instance["context"], instance["images_path"], instance.get("choice_list")
    if [int(number) for number in PLACEHOLDER.findall(context)] != list(range(1, len(images) + 1)):
        return None
    if choices:
        # GPR1200 can have more than 26 options, so the official prompt leaves out its letters.
        lines = [choice if task == "GPR1200" else f"{chr(65 + index)}. {choice}"
                 for index, choice in enumerate(map(str, choices))]
        context += "\nChoice list: \n" + "\n".join(lines) + "\nYour answer is: "
    if "NeedleInAHaystack" in task:
        metric = "mile-needle"
    elif "MMCoQA" in task:
        metric = "mile-contains"
    else:
        metric = {"open-ended": "mile-rouge-l", "multi-choice": "mile-choice"}[meta["question_type"]]
    instruction = meta["task_instruction"][row["task_instruction_id"]]
    return dict(subtask=task, source_id=str(row["sample_id"]),
                prompt=instruction + "\n" + PLACEHOLDER.sub(IMAGE, context),
                images=[f"{task}/images/{image}" for image in images], metric=metric,
                answer=str(row["response"]), choices=[str(choice) for choice in choices or []])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_prepare_arguments(parser, "MileBench")
    parser.add_argument("--parts", nargs="+", type=int, choices=range(6), default=list(range(6)),
                        help="archive parts to use, 2 to 4 GB each with different tasks (default: all six)")
    args = parser.parse_args()
    check_prepare_arguments(parser, args)
    root = args.data_root
    parts = sorted(set(args.parts))

    candidates = []
    for part in parts:
        archive = f"MileBench_part{part}.tar.gz"
        index = root / f"part{part}-tasks.json"
        if not index.is_file():
            found = unpack(get_archive(root, REPO, REVISION, archive, args.download), root, is_annotation)
            index.write_text(json.dumps(sorted(found)) + "\n")
        samples = []
        for path in json.loads(index.read_text()):
            task = path.split("/")[0]
            data = json.loads((root / path).read_text(encoding="utf-8"))
            rows = [sample for row in data["data"] if (sample := mile_sample(task, data["meta_data"], row))]
            if skipped := len(data["data"]) - len(rows):
                print(f"{task}: skipped {skipped} rows with inconsistent image placeholders")
            samples.extend(pick_candidates(rows, args.candidates, args.seed, task))
        images = {image for sample in samples for image in sample["images"]}
        if not all((root / image).is_file() for image in images):
            unpack(get_archive(root, REPO, REVISION, archive, args.download), root, images.__contains__)
        candidates.extend(samples)
    write_study(root, "MileBench", candidates, args, dict(repo=REPO, revision=REVISION, parts=parts))


if __name__ == "__main__":
    main()
