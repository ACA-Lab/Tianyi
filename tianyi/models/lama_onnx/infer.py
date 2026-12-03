"""Repair masked 512×512 RGB crops with LaMa ONNX."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image


def load_model():
    model = hf_hub_download(
        repo_id="Carve/LaMa-ONNX",
        revision="c3c0c9e468934d62e79c329e35d82dd09ff8c444",
        filename="lama_fp32.onnx",
    )
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        model,
        sess_options=options,
        providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("LaMa requires the ONNX Runtime CUDA provider")
    session.disable_fallback()
    return session


def inpaint(session, image_path, mask_path, output_path):
    with Image.open(image_path) as source, Image.open(mask_path) as mask_source:
        if source.size != (512, 512) or mask_source.size != source.size:
            raise ValueError("The source and mask must both be 512×512")
        image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
        mask = (np.asarray(mask_source.convert("L")) > 0).astype(np.float32)
    image_input, mask_input = session.get_inputs()
    prediction = session.run(
        None,
        {
            image_input.name: np.ascontiguousarray(image.transpose(2, 0, 1)[None]),
            mask_input.name: np.ascontiguousarray(mask[None, None]),
        },
    )[0]
    if prediction.shape != (1, 3, 512, 512) or not np.isfinite(prediction).all():
        raise ValueError("LaMa returned an invalid image")
    pixels = np.uint8(np.clip(prediction[0].transpose(1, 2, 0) / 255.0, 0, 1) * 255)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image")
    source.add_argument("--requests", type=Path)
    parser.add_argument("--mask")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.image and not (args.mask and args.output):
        parser.error("--image requires --mask and --output")

    session = load_model()
    if args.requests:
        with args.requests.open() as requests:
            for line in requests:
                row = json.loads(line)
                inpaint(session, row["model_image"], row["mask"], row["output"])
    else:
        inpaint(session, args.image, args.mask, args.output)


if __name__ == "__main__":
    main()
