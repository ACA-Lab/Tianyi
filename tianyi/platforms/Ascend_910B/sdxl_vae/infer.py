from functools import partial

from tianyi.models.vae_reconstruction import main
from tianyi.platforms.Ascend_910B.vae import load_vae, reconstruct

load_model = partial(load_vae, "sdxl_vae")


if __name__ == "__main__":
    main(load_model, reconstruct)
