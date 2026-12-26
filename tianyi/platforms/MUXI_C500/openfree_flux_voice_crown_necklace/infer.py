"""Run the FLUX Voice Crown Necklace LoRA on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import peft.tuners.lora.model as lora
from diffusers.pipelines.flux import pipeline_flux
from torch.nn import functional as F

from tianyi.models.openfree_flux_voice_crown_necklace import infer
from tianyi.platforms.MUXI_C500.diffusion_noise import initial_noise


def t5_output(layer, x):
    # Round the running sum to BF16 after each group of T5 channels.
    total = 0
    for start, end in ((0, 3456), (3456, 6912), (6912, 10240)):
        part = F.linear(x[..., start:end].float(), layer.weight[:, start:end].float())
        total = (total + part).bfloat16().float()
    return total.bfloat16()


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    layer = pipe.text_encoder_2.encoder.block[0].layer[-1].DenseReluDense.wo
    target = "_old_forward" if hasattr(layer, "_hf_hook") else "forward"
    setattr(layer, target, partial(t5_output, layer))
    return pipe


if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    with patch.object(pipeline_flux, "randn_tensor", initial_noise):
        infer.run_cli(
            load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
