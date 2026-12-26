"""Reconstruct a mesh from an RGBA foreground image on MLU590."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download

from tianyi.platforms.MLU_590.precision import set_precision

DEVICE = "mlu:0"
CONFIG = Path(__file__).resolve().parents[3] / "models/triposg/config.json"


@torch.inference_mode()
def reconstruct(images, output):
    sys.modules["transformer_engine"] = None
    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    from image_process import prepare_image
    from transformers import Dinov2Model
    from triposg.models.autoencoders import TripoSGVAEModel
    from triposg.models.transformers import TripoSGDiTModel
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline

    from tianyi.models.triposg.infer import generate_mesh

    set_precision()
    torch.backends.cnnl.deterministic = False
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(8)
    settings = json.loads(CONFIG.read_text())
    checkpoint = Path(snapshot_download(**settings["checkpoint"]))
    image = prepare_image(str(images["front"]), bg_color=np.ones(3), device=DEVICE)
    components = {}
    for name, component in (
        ("vae", TripoSGVAEModel),
        ("transformer", TripoSGDiTModel),
        ("image_encoder_dinov2", Dinov2Model),
    ):
        model, loading = component.from_pretrained(
            checkpoint / name,
            torch_dtype=torch.float16,
            local_files_only=True,
            output_loading_info=True,
        )
        if any(loading.values()):
            raise ValueError(
                f"Incomplete TripoSG checkpoint component {name}: {loading}"
            )
        components[name] = model.to(DEVICE, torch.float16).eval()
    model = TripoSGPipeline.from_pretrained(
        checkpoint, torch_dtype=torch.float16, local_files_only=True, **components
    ).to(DEVICE, torch.float16)
    generate_mesh(model, image, output, DEVICE)


if __name__ == "__main__":
    from tianyi.models.triposg.infer import main

    main(reconstruct)
