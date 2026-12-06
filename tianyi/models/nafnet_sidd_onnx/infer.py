"""Denoise an RGB image using the fp32 NAFNet-SIDD-width64 ONNX graph."""

from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        hf_hub_download(**config["checkpoint"]),
        sess_options=options,
        providers=["CUDAExecutionProvider"],
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("NAFNet requires the CUDA execution provider.")
    session.disable_fallback()
    return session


def edit(session, request, sampling):
    with Image.open(request["image"]) as source:
        rgb = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
    pred = session.run(None, {"input": tensor})[0]
    image = (np.clip(pred[0].transpose(1, 2, 0), 0, 1) * 255).round().astype(np.uint8)
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
