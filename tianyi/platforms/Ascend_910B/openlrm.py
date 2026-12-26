"""Export OpenLRM meshes on Ascend 910B."""

import json
import os
from pathlib import Path

os.environ["XFORMERS_DISABLED"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import torch

from tianyi.models import openlrm
from tianyi.models.openlrm import run as run
from tianyi.platforms.Ascend_910B.device import use_fp32


class MeshInferrer(openlrm.MeshInferrer):
    @property
    def device(self):
        return torch.device("npu:0")

    @torch.no_grad()
    def export(self, image, output):
        super().export(image, output)


def load(name, loader=openlrm.load_obj_checkpoint):
    use_fp32()
    path = Path(openlrm.__file__).parent / name / "config.json"
    return MeshInferrer(json.loads(path.read_text()), loader)
