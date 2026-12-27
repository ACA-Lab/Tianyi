from tianyi.models.bizgen.infer import load_pipeline
from tianyi.platforms.Ascend_910B.euler_scalars import use_euler_scalars
from tianyi.platforms.Ascend_910B.sdxl import main, use_clip_activations


def load_bizgen(config, device):
    pipe = load_pipeline(config, device=device)
    use_clip_activations(pipe)
    return use_euler_scalars(pipe)


if __name__ == "__main__":
    main("bizgen", load_bizgen)
