"""Edit an image with Nunchaku Qwen-Image-Edit INT4 on MetaX C500."""

from pathlib import Path
from types import MethodType

import torch
from accelerate import init_empty_weights
from diffusers import QwenImageEditPipeline, QwenImageTransformer2DModel
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from torch import nn

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MUXI_C500.nunchaku_flux_fill.transformer import read_checkpoint

from .ops import Modulation, SVDQLinear

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/nunchaku_qwen_image_edit/config.json"
)


class QKVPart(nn.Module):
    """Serve Diffusers' consecutive Q, K and V calls from one packed projection."""

    def __init__(self, parts, projection=None):
        super().__init__()
        self.parts = parts
        self.projection = projection

    def forward(self, x):
        if self.projection is not None:
            self.parts.extend(self.projection(x).chunk(3, dim=-1))
        return self.parts.pop(0)


def modulate(self, x, mod_params, index=None):
    # The checkpoint already includes the unit offset in the scale.
    shift, scale, gate = mod_params.chunk(3, dim=-1)
    return x * scale[:, None] + shift[:, None], gate[:, None]


def load_transformer(path, *, shared_timestep=False):
    config, state = read_checkpoint(path)
    if shared_timestep:
        # Nunchaku 1.0.1 uses one timestep for both streams in the 2511 blocks.
        config["zero_cond_t"] = False
    with init_empty_weights(include_buffers=False):
        model = QwenImageTransformer2DModel.from_config(config)
    for i, block in enumerate(model.transformer_blocks):
        block._modulate = MethodType(modulate, block)
        prefix = f"transformer_blocks.{i}."
        names = [
            k.removesuffix(".qweight")
            for k in state
            if k.startswith(prefix) and k.endswith(".qweight")
        ]
        for name in names:
            parent, field = name.removeprefix(prefix).rsplit(".", 1)
            module = block.get_submodule(parent)
            if parent in ("img_mod", "txt_mod"):
                setattr(module, field, Modulation(state, name))
                continue
            projection = SVDQLinear(state, name)
            if field in ("to_qkv", "add_qkv_proj"):
                parts = []
                for part in "qkv":
                    layer = QKVPart(parts, projection if part == "q" else None)
                    setattr(module, field.replace("qkv", part), layer)
            else:
                setattr(module, field, projection)
    model.load_state_dict(state, assign=True)
    return model.eval()


def load_pipeline(
    config, *, pipeline_class=QwenImageEditPipeline, shared_timestep=False
):
    torch.backends.cuda.matmul.allow_tf32 = False
    transformer = load_transformer(
        Path(hf_hub_download(**config["transformer"])), shared_timestep=shared_timestep
    )
    base = snapshot_download(
        **config["base"],
        allow_patterns=[
            "model_index.json",
            "processor/*",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "vae/*",
        ],
    )
    pipe = pipeline_class.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.enable_model_cpu_offload()
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipe, request, sampling, image, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, CONFIG, __doc__)
