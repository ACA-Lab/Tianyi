from tianyi.platforms.Ascend_910B.euler_scalars import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main, use_clip_activations


def load_kohaku(config, device):
    pipe = load_pipeline(config, device=device)
    use_clip_activations(pipe)
    return pipe


if __name__ == "__main__":
    main("kohaku_xl_epsilon", load_kohaku)
