"""Run the FLUX Voice Crown Necklace LoRA on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import peft.tuners.lora.model as lora
from diffusers.pipelines.flux import pipeline_flux

from tianyi.models.openfree_flux_voice_crown_necklace import infer
from tianyi.platforms.MUXI_C500.openfree_flux_pepe.infer import initial_noise, t5_output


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
