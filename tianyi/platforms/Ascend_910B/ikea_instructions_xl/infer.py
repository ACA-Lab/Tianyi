from tianyi.models.stable_diffusion_xl import load_lora_pipeline
from tianyi.platforms.Ascend_910B.euler_scalars import use_euler_scalars
from tianyi.platforms.Ascend_910B.sdxl import main, use_clip_activations


def load_ikea(config, device):
    pipe = load_lora_pipeline(config, device=device)
    use_clip_activations(pipe)
    return use_euler_scalars(pipe)


if __name__ == "__main__":
    main("ikea_instructions_xl", load_ikea)
