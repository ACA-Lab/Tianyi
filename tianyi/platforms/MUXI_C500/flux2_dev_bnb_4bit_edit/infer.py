"""Edit a reference image with the packed NF4 FLUX.2 dev checkpoint on C500."""

import ctypes
import json
from pathlib import Path

import diffusers
import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from torch import nn
from transformers import (
    Mistral3Config,
    Mistral3ForConditionalGeneration,
    PixtralProcessor,
)

from tianyi.models.image_to_image import run_cli

read_nf4 = ctypes.CDLL("/opt/tianyi/flux2/nf4.so").read_nf4
read_nf4.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p]
read_nf4.restype = ctypes.c_int


class NF4Linear(nn.Module):
    """Keep the packed checkpoint on device and unpack one layer per call."""

    def __init__(self, linear, packed, scale, codebook):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.register_buffer("packed", packed)
        self.register_buffer("scale", scale)
        self.register_buffer("codebook", codebook)

    def forward(self, x):
        weight = x.new_empty(
            (self.out_features, self.in_features), dtype=torch.bfloat16
        )
        error = read_nf4(
            self.packed.data_ptr(),
            self.scale.data_ptr(),
            self.codebook.data_ptr(),
            weight.data_ptr(),
            self.packed.numel(),
            torch.cuda.current_stream().cuda_stream,
        )
        if error:
            raise RuntimeError(f"MACA NF4 unpack failed with error {error}")
        return nn.functional.linear(x, weight)


def load_component(folder):
    config = json.loads((folder / "config.json").read_text())
    config.pop("quantization_config")
    text_encoder = folder.name == "text_encoder"
    with init_empty_weights():
        if text_encoder:
            model = Mistral3ForConditionalGeneration(Mistral3Config.from_dict(config))
        else:
            model = diffusers.Flux2Transformer2DModel.from_config(config)

    weights = {}
    for shard in folder.glob("*-of-*.safetensors"):
        weights.update(load_file(shard))
    for name in model.state_dict():
        key = name
        if text_encoder:
            # The released shards use the older Mistral language model prefix.
            key = name.removeprefix("model.").replace(
                "language_model.", "language_model.model."
            )
            if name == "lm_head.weight":
                key = "language_model.lm_head.weight"
        path = name.rsplit(".", 1)[0]
        layer = model.get_submodule(path)
        weight = weights.pop(key)
        if weight.dtype == torch.uint8:
            model.set_submodule(
                path,
                NF4Linear(
                    layer,
                    weight,
                    weights.pop(key + ".absmax"),
                    weights.pop(key + ".quant_map"),
                ),
            )
        else:
            layer.weight = nn.Parameter(weight, requires_grad=False)
    return model.eval()


def load_pipeline(config):
    root = Path(snapshot_download(config["repo_id"], revision=config["revision"]))
    pipe = diffusers.Flux2Pipeline(
        text_encoder=load_component(root / "text_encoder"),
        transformer=load_component(root / "transformer"),
        tokenizer=PixtralProcessor.from_pretrained(root / "tokenizer"),
        vae=diffusers.AutoencoderKLFlux2.from_pretrained(
            root / "vae", torch_dtype=torch.bfloat16
        ),
        scheduler=diffusers.FlowMatchEulerDiscreteScheduler.from_pretrained(
            root / "scheduler"
        ),
    )
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    torch.set_num_threads(4)
    diffusers.utils.import_utils._flash_attn_available = False
    from tianyi.models.flux2_dev_bnb_4bit_edit import infer

    run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
