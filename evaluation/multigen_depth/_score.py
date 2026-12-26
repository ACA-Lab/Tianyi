"""Apply the ControlNet++ depth RMSE formula to the fixed MultiGen sample."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import mse_loss
from torchvision.transforms.functional import to_pil_image
from transformers import DPTForDepthEstimation, DPTImageProcessor

CONFIG = Path(__file__).with_name("fixture.json")
SIZE = (512, 512)


def normalized_label(guide):
    with Image.open(guide) as image:
        label = np.asarray(image.convert("RGB").resize(SIZE, Image.Resampling.NEAREST))
    low, high = float(label.min()), float(label.max())
    if high <= low:
        raise ValueError(f"Constant depth annotation: {guide}")
    pixels = ((label - low) / (high - low) * 255.0).astype(np.uint8)
    return np.asarray(Image.fromarray(pixels).convert("L"))


def prediction_image(depth):
    return (
        to_pil_image((depth / depth.max()).cpu())
        .convert("RGB")
        .resize(SIZE, Image.Resampling.BILINEAR)
        .convert("L")
    )


def pixel_rmse(prediction, label):
    pred = torch.from_numpy(prediction.astype(np.float32))
    target = torch.from_numpy(label.astype(np.float32))
    return float(mse_loss(pred, target).sqrt())


def summarize(rows):
    return {
        "metric": "multigen_depth_rmse",
        "rows": len(rows),
        "generations": sum(len(row["group_rmse"]) for row in rows),
        "aggregate_rmse": float(
            np.mean([value for row in rows for value in row["group_rmse"]])
        ),
        "per_example": rows,
    }


@torch.inference_mode()
def main(*, device="cuda"):
    torch.set_num_threads(8)
    if device == "cuda":
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    output = Path("/outputs")
    fixture = json.loads(CONFIG.read_text())
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    processor = DPTImageProcessor.from_pretrained(**fixture["metric_model"])
    dpt = (
        DPTForDepthEstimation.from_pretrained(
            **fixture["metric_model"], use_safetensors=True
        )
        .to(device)
        .eval()
    )
    rows = []
    for index, request in enumerate(requests):
        folder = Path(request["output"])
        label = normalized_label(request["image"])
        images = []
        for group in range(fixture["generations_per_row"]):
            with Image.open(folder / f"{group}.png") as image:
                images.append(image.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt").to(device)
        depths = dpt(**inputs).predicted_depth
        scores = []
        for group, depth in enumerate(depths):
            prediction = prediction_image(depth)
            prediction.save(folder / f"{group}_depth.png")
            scores.append(pixel_rmse(np.asarray(prediction), label))
        rows.append(
            {
                "row_idx": index,
                "group_rmse": scores,
                "row_mean_rmse": float(np.mean(scores)),
            }
        )
    result = summarize(rows)
    (output / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"MultiGen depth RMSE = {result['aggregate_rmse']:.10f}")


if __name__ == "__main__":
    main()
