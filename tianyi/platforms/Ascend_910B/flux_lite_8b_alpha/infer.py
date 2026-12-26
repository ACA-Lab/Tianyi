from tianyi.models.flux_checkpoint import load_pipeline
from tianyi.platforms.Ascend_910B.flux import main


def load_lite(config):
    options = dict(config, dtype="float16", upcast_vae=True, cpu_offload=False)
    pipe = load_pipeline(options, device="npu:0")
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    main("flux_lite_8b_alpha", load_lite)
