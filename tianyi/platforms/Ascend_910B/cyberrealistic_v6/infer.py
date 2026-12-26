from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.platforms.Ascend_910B.stable_diffusion import main


def load_pipeline(config, device):
    return load_sd15_single_file(
        {"checkpoint": config["checkpoint"]}, device=device, upcast_vae=False
    )


if __name__ == "__main__":
    main("cyberrealistic_v6", load_pipeline)
