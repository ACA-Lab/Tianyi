"""Render the COCO subset and rank its paired captions on MLU590."""

import json
from pathlib import Path

from tianyi.platforms.MLU_590.shap_e_img2img.infer import (
    CONFIG,
    load_pipeline,
    reconstruct,
)


def main():
    config = json.loads(CONFIG.read_text())
    pipe = load_pipeline(config)

    from evaluation.coco_shap_e.evaluate import samples
    from evaluation.coco_shap_e.score import score

    output = Path("/outputs")
    rows = samples(output)
    for row in rows:
        reconstruct(pipe, row, config["sampling"])
    del pipe
    metrics = score(rows, device="mlu:0")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"CLIP R-Precision@1: {metrics['value']:.4f}")


if __name__ == "__main__":
    main()
