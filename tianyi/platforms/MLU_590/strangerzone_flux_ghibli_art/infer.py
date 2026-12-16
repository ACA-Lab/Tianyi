"""Generate a FLUX Ghibli Art image on MLU590."""

from functools import partial

from tianyi.platforms.MLU_590.flux_lora_rms_norm import load_with_cpu_rope, run


def prepare(pipe):
    # PEFT restores offload hooks without passing the original device.
    pipe.enable_model_cpu_offload = partial(
        pipe.enable_model_cpu_offload, device="mlu:0"
    )


if __name__ == "__main__":
    loader = partial(load_with_cpu_rope, prepare_pipeline=prepare)
    run("strangerzone_flux_ghibli_art", __doc__, loader)
