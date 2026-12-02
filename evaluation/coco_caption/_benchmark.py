"""Prepare the frozen COCO subset and compute regex-tokenized CIDEr-D and BLEU."""

import argparse
import json
import re
from pathlib import Path

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider

from evaluation.coco_images import coco_sources

OUTPUT = Path("/outputs")
WORD = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
PROMPT = "Describe the image in one concise sentence. Do not include analysis."


def tokenize(text):
    return " ".join(WORD.findall(text.lower().replace("’", "'")))


def prepare(output, fixtures):
    with (output / "requests.jsonl").open("w") as f:
        for row, source in coco_sources(output, fixtures):
            request = {
                "image": str(source),
                "prompt": PROMPT,
                "seed": row["seed"],
                "output": str(output / "captions" / f"{row['image_id']}.txt"),
            }
            f.write(json.dumps(request) + "\n")


def score(output, fixtures):
    hypotheses, references = {}, {}
    captions = []
    for row in fixtures:
        key = row["image_id"]
        caption = (output / "captions" / f"{key}.txt").read_text().strip()
        hypotheses[key] = [tokenize(caption)]
        references[key] = [tokenize(text) for text in row["references"]]
        captions.append({"image_id": key, "caption": caption})
    bleu, bleu_each = Bleu(4).compute_score(references, hypotheses, verbose=0)
    cider, cider_each = Cider(n=4, sigma=6.0).compute_score(references, hypotheses)
    for i, row in enumerate(captions):
        row["CIDEr-D"] = float(cider_each[i])
        row["BLEU"] = [float(series[i]) for series in bleu_each]
    result = {
        "CIDEr-D": float(cider),
        "BLEU": [float(value) for value in bleu],
        "captions": captions,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"CIDEr-D {cider:.6f}, BLEU-4 {bleu[3]:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "score"])
    fixtures = json.loads(Path(__file__).with_name("samples.json").read_text())
    if parser.parse_args().action == "prepare":
        prepare(OUTPUT, fixtures)
    else:
        score(OUTPUT, fixtures)
