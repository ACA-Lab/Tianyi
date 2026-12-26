"""Repair masked 512×512 RGB crops with LaMa on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.lama_onnx import infer
from tianyi.platforms.MLU_590.lama_onnx.graph import LamaOnnxGraph


def load_model():
    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    return LamaOnnxGraph(Path(infer.download_model()), "mlu:0")


@torch.inference_mode()
def predict(model, image, mask):
    return model(torch.from_numpy(image), torch.from_numpy(mask)).cpu().numpy()


if __name__ == "__main__":
    infer.main(load_model, predict)
