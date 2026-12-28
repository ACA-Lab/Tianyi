from tianyi.models.stable_diffusion import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import cpu_pndm, main


def load(config, *, device):
    return cpu_pndm(load_pipeline(config, device=device))


if __name__ == "__main__":
    main("srkay_man", load)
