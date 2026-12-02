"""Load the mixed-precision HunyuanVideo pipeline."""


def load_hunyuanvideo(config):
    import torch
    from diffusers import HunyuanVideoPipeline, HunyuanVideoTransformer3DModel

    transformer = HunyuanVideoTransformer3DModel.from_pretrained(
        **config["base"], subfolder="transformer", torch_dtype=torch.bfloat16
    )
    pipe = HunyuanVideoPipeline.from_pretrained(
        **config["base"], transformer=transformer, torch_dtype=torch.float16
    )
    pipe.vae.enable_tiling()
    return pipe
