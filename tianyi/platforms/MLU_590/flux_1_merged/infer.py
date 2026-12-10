"""Generate images with FLUX.1 Merged on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    from diffusers.models.embeddings_flux_036 import get_1d_rotary_pos_embed
    from diffusers.models.transformers import transformer_flux

    from tianyi.models.flux_checkpoint import load_pipeline as load_flux

    torch.set_num_threads(8)
    set_precision()
    transformer_flux.get_1d_rotary_pos_embed = get_1d_rotary_pos_embed
    position_embedding = transformer_flux.FluxPosEmbed
    forward = position_embedding.forward

    def forward_mlu(self, ids):
        # Keep the original FP64 frequency calculation on CPU.
        ids_cpu = ids.detach().cpu()
        cached = getattr(self, "_cpu_rope_cache", None)
        if cached is not None and cached[1][0].device == ids.device:
            if torch.equal(cached[0], ids_cpu):
                return cached[1]
        tables = tuple(table.to(ids.device) for table in forward(self, ids_cpu))
        self._cpu_rope_cache = (ids_cpu.clone(), tables)
        return tables

    position_embedding.forward = forward_mlu
    pipe = load_flux(config, device="mlu:0")
    # Keep offloaded weights in RAM across denoising steps.
    with torch.no_grad():
        for model in (
            pipe.text_encoder,
            pipe.text_encoder_2,
            pipe.transformer,
            pipe.vae,
        ):
            for parameter in model.parameters():
                parameter.data = parameter.detach().clone()
    return pipe


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/flux_1_merged/config.json"
    run_cli(
        load_pipeline,
        config,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
