"""Reconstruct a low-polygon mesh from points and normals on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.meshanything.infer import load_pipeline, main
from tianyi.platforms.MLU_590.meshanything.precision import (
    FourierFeatures,
    InputProjection,
    replace_norms,
)


def load_model():
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    model = load_pipeline("mlu:0")
    replace_norms(model)
    encoder = model.point_encoder.model.shape_model.encoder
    encoder.fourier_embedder = FourierFeatures(encoder.fourier_embedder.frequencies)
    encoder.input_proj = InputProjection(encoder.input_proj)
    return model.eval()


if __name__ == "__main__":
    main(load_model)
