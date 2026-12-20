"""Edit an image with FLUX.2 Klein Base 9B Enhanced Details on MetaX C500."""

from functools import partial
from pathlib import Path

import peft.tuners.lora.model as lora

from tianyi.models.klein_base_9b_enhanced_details_lora import infer
from tianyi.platforms.MUXI_C500._matmul import matmul


def project(layer, x):
    # A100 rounds each 1024-channel partial product to BF16 before the FP32 sum.
    total = 0
    for features, weights in zip(
        x[0].split(1024, dim=1), layer.weight.split(1024, dim=1)
    ):
        total = total + matmul(features, weights.T).bfloat16().float()
    return total.unsqueeze(0).to(x)


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    layer = pipe.transformer.proj_out
    target = "_old_forward" if hasattr(layer, "_hf_hook") else "forward"
    setattr(layer, target, partial(project, layer))
    return pipe


if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    infer.run_cli(
        load_pipeline,
        partial(infer.edit, image_list=False, generator_device="cpu"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
