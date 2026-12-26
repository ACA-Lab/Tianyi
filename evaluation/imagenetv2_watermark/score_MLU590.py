"""Apply the shared ImageNetV2 evaluation to the MLU590 watermark runner."""

import json
from pathlib import Path

from evaluation.imagenetv2_watermark.score import (
    prepare_images,
    score_images,
    summarize,
)
from tianyi.platforms.MLU_590.watermark_anything import infer


def main():
    output = Path("/outputs")
    records = output / "per_image.jsonl"
    score_images(prepare_images(output), infer, "mlu:0", output, records)
    with records.open() as stream:
        metrics = summarize([json.loads(line) for line in stream])
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
