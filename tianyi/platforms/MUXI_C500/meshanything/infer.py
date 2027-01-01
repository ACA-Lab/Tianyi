"""Reconstruct a low-polygon mesh from points and normals on MetaX C500."""

from types import MethodType

import torch
from torch.nn import functional as F

from tianyi.models.meshanything.infer import load_pipeline, main


def _project_kv(self, x):
    # Split points to avoid the C500 long-matrix kernel while keeping K/V pairs intact.
    return torch.cat(
        [F.linear(rows, self.weight, self.bias) for rows in x.split(256, dim=-2)],
        dim=-2,
    )


def load_model():
    model = load_pipeline()
    projection = model.point_encoder.model.shape_model.encoder.cross_attn.attn.c_kv
    projection.forward = MethodType(_project_kv, projection)
    return model


if __name__ == "__main__":
    main(load_model)
