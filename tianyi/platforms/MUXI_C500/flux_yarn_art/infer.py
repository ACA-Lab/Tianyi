"""Generate images with the FLUX Yarn Art LoRA on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.flux import pipeline_flux

from tianyi.models.flux_yarn_art import infer
from tianyi.platforms.MUXI_C500._philox import flux_randn_tensor


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    embeddings = torch.load("/assets/t5.pt", weights_only=True)

    def t5_embeddings(prompt, device, **kwargs):
        return embeddings[prompt[0]].to(device)

    pipe._get_t5_prompt_embeds = t5_embeddings
    return pipe


if __name__ == "__main__":
    with patch.object(pipeline_flux, "randn_tensor", flux_randn_tensor):
        infer.run_cli(
            load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
        )
