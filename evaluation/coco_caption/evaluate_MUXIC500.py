"""Evaluate image captioning or text-to-image generation on COCO val2014."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation._clipscore_MUXIC500 import MODEL, ROOT, benchmark
from evaluation.coco_images import annotation_archive


def prompts():
    with annotation_archive() as archive:
        captions = json.loads(archive.read("annotations/captions_val2014.json"))
    by_image = {}
    for caption in captions["annotations"]:
        by_image.setdefault(caption["image_id"], caption["caption"])
    return [by_image[image_id] for image_id in sorted(by_image)[:5000]]


def caption_benchmark(args):
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "coco_caption25_muxic500"
    )
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/coco-caption",
    }
    cpu = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.coco_caption._benchmark",
    ]
    if not args.score_only:
        subprocess.run([*cpu, "prepare"], env=env, check=True)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    subprocess.run([*cpu, "score"], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(
            MODEL,
            "llava_llama3_8b_v11",
            "qwen3_vl_4b_instruct",
            "qwen3_vl_8b_instruct",
            "qwen3_vl_8b_thinking_max_gguf",
            "qwen25_vl_7b_instruct",
            "qwen25_vl_3b_instruct",
        ),
        default=MODEL,
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--prepare", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.model == MODEL:
        benchmark(
            "evaluation.coco_caption.evaluate_MUXIC500",
            "coco_caption",
            prompts,
            2227,
            args=args,
        )
    else:
        caption_benchmark(args)


if __name__ == "__main__":
    main()
