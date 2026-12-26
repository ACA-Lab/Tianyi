"""Embed a 32-bit message in an RGB image with Watermark Anything."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from notebooks import inference_utils
from PIL import Image
from torchvision.utils import save_image
from watermark_anything.data.metrics import msg_predict_inference


def select_device(index):
    device = torch.device("cuda", index)
    torch.cuda.set_device(device)
    return device


def load_model(device):
    checkpoint = json.loads(Path(__file__).with_name("config.json").read_text())[
        "checkpoint"
    ]
    params = (
        Path(inference_utils.__file__).resolve().parents[1] / "checkpoints/params.json"
    )
    weights = hf_hub_download(**checkpoint)
    return inference_utils.load_model_from_checkpoint(params, weights).to(device).eval()


def image_tensor(image, device):
    return (
        inference_utils.default_transform(image.convert("RGB")).unsqueeze(0).to(device)
    )


@torch.inference_mode()
def embed(model, cover, bits):
    message = cover.new_tensor([bits])
    return model.embed(cover, message)["imgs_w"].clamp(-1, 1)


def to_rgb(tensor):
    return inference_utils.unnormalize_img(tensor).clamp(0, 1)


@torch.inference_mode()
def recover(model, image):
    preds = model.detect(image)["preds"]
    decoded = msg_predict_inference(preds[:, 1:], preds[:, :1].sigmoid())
    return decoded[0].int().cpu().tolist()


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--message", required=True, help="32 binary digits")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.message) != 32 or set(args.message) - {"0", "1"}:
        parser.error("--message requires exactly 32 binary digits")
    model = load_model(device)
    with Image.open(args.image) as image:
        cover = image_tensor(image, device)
    marked = embed(model, cover, list(map(int, args.message)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_image(to_rgb(marked).cpu(), args.output)


if __name__ == "__main__":
    main()
