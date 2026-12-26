from tianyi.models.diffusion_lora import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main


def load_storyboard(config, device):
    pipe = load_pipeline(config, device=device)
    pipe.set_adapters(
        pipe.get_active_adapters(), adapter_weights=[config["lora_scale"]]
    )
    return pipe


if __name__ == "__main__":
    main("storyboard_sketch", load_storyboard)
