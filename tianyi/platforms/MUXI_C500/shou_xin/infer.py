"""Generate pencil sketches with Shou Xin on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch.nn import functional as F

from tianyi.models.diffusion_lora import _load_base
from tianyi.models.text_to_image import run_cli


def project(layer, x):
    # Round the FLUX projection to BF16 before adding the bias.
    return F.linear(x, layer.weight) + layer.bias


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe, _ = _load_base(config)
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)

    for name, layer in pipe.transformer.named_modules():
        if name.endswith(("to_q", "to_k", "to_v")):
            linear = getattr(layer, "base_layer", layer)
            if type(linear) is torch.nn.Linear and linear.bias is not None:
                linear.forward = partial(project, linear)
    pipe.to("cuda:0")
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
