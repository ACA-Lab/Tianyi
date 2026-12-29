from tianyi.models.stable_diffusion import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import cpu_multistep, main


def load(config, *, device):
    return cpu_multistep(load_pipeline(config, device=device))


if __name__ == "__main__":
    main("chilloutmix_windwhinny", load)
