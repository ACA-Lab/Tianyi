"""Generate isometric illustrations with FLUX.1-dev on MLU590."""

import inspect
from functools import partial

from tianyi.platforms.MLU_590.flux_lora_philox import run


def prepare_pipeline(pipe):
    # Diffusers 0.30 reinstalls the offload hooks without a device after loading a LoRA.
    pipe.enable_model_cpu_offload = partial(
        pipe.enable_model_cpu_offload, gpu_id=0, device="mlu"
    )
    transformer = inspect.getmodule(type(pipe.transformer))
    rope = transformer.rope

    def position_embedding(pos, dim, theta):
        # This version computes the frequencies in float64.
        return rope(pos.cpu(), dim, theta).to(pos.device)

    transformer.rope = position_embedding


if __name__ == "__main__":
    run("flux_isometric_skeumorphic", __doc__, prepare_pipeline=prepare_pipeline)
