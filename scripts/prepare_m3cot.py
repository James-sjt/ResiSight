#!/usr/bin/env python3
"""Download the M3CoT training split and write the ResiSight training manifest.

Only the examples listed in ``data/m3cot_train_ids.txt`` are written, in that order.
Images are saved as PNG files next to the manifest.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from resisight.data.m3cot import (
    DATASET_NAME,
    DATASET_REVISION,
    DATASET_SPLIT,
    image_path,
    materialize_image,
    sample_id,
    training_record,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/m3cot"))
    parser.add_argument("--ids", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "m3cot_train_ids.txt")
    parser.add_argument("--revision", default=DATASET_REVISION)
    args = parser.parse_args()

    from datasets import load_dataset

    wanted = [line.strip() for line in args.ids.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(wanted) != len(set(wanted)):
        raise ValueError("The ID list contains duplicates")
    dataset = load_dataset(DATASET_NAME, revision=args.revision, split=DATASET_SPLIT)
    position = {sample_id(value): index for index, value in enumerate(dataset["id"])}
    missing = [identifier for identifier in wanted if identifier not in position]
    if missing:
        raise ValueError(f"{len(missing)} listed IDs are absent from M3CoT; first: {missing[:5]}")

    output_dir = args.output_dir.resolve()
    images = output_dir / "images"
    manifest = output_dir / "train.jsonl"
    temporary = manifest.with_suffix(".jsonl.tmp")
    output_dir.mkdir(parents=True, exist_ok=True)
    placeholders = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for identifier in wanted:
            row = dict(dataset[position[identifier]])
            file = image_path(images, identifier)
            placeholder = materialize_image(row.get("image"), file)
            placeholders += int(placeholder)
            record = training_record(row, image_file=file, placeholder=placeholder)
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
    temporary.replace(manifest)
    print(json.dumps({"manifest": str(manifest), "records": len(wanted),
                      "image_placeholders": placeholders}, indent=2))


if __name__ == "__main__":
    main()
