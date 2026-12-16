"""Generate Chroma1 Flash images on a single MetaX C500."""

from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F
from diffusers import ChromaPipeline, FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download

from tianyi.models.chroma1_flash import infer
from tianyi.models.text_to_image import run_cli


def project(layer, hidden_states):
    # Round the running sum to FP16 after each 1024-channel dot product.
    inputs = hidden_states.split(1024, dim=-1)
    weights = layer.weight.split(1024, dim=1)
    output = F.linear(inputs[0].float(), weights[0].float()).half()
    for x, weight in zip(inputs[1:], weights[1:], strict=True):
        output = (output.float() + F.linear(x.float(), weight.float())).half()
    return output


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    pipe = ChromaPipeline.from_pretrained(
        snapshot_download(**config["checkpoint"]), torch_dtype=torch.float16
    ).to("cuda", torch.float16)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(**config["scheduler"])
    for block in pipe.text_encoder.encoder.block:
        attention = block.layer[0].SelfAttention
        for layer in (attention.q, attention.k, attention.v, attention.o):
            layer.forward = MethodType(project, layer)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
