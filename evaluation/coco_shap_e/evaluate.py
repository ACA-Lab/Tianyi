"""Evaluate Shap-E Img2Img on 25 COCO val2014 images and paired captions."""

import argparse
import json
from pathlib import Path

from evaluation.coco_images import annotation_archive, coco_sources
from evaluation.coco_shap_e.score import score
from tianyi.models.shap_e_img2img.infer import CONFIG, load_pipeline, reconstruct


def samples(output):
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    with annotation_archive() as archive:
        with archive.open("annotations/captions_val2014.json") as stream:
            annotations = json.load(stream)["annotations"]
    captions = {row["id"]: row["caption"] for row in annotations}
    return [
        {
            "image": source,
            "output": output
            / "views"
            / f"coco_val2014_caption_{row['caption_id']:012d}",
            "seed": 42 + index,
            "caption": captions[row["caption_id"]],
            "caption_id": row["caption_id"],
        }
        for index, (row, source) in enumerate(coco_sources(output, fixtures))
    ]


def generate_views(rows, load=load_pipeline):
    config = json.loads(CONFIG.read_text())
    pipe = load(config)
    for row in rows:
        reconstruct(pipe, row, config["sampling"])


def main(load=load_pipeline):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    output = args.output_dir
    rows = samples(output)
    generate_views(rows, load)
    (output / "metrics.json").write_text(json.dumps(score(rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
