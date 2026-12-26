from wan_vae import WanVAE

from tianyi.models.lightx2v_wan21_vae.infer import load_model as load_vae
from tianyi.models.lightx2v_wan21_vae.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model(config):
    use_fp32()
    return load_vae(config, device="npu:0", vae_class=WanVAE)


if __name__ == "__main__":
    main(loader=load_model)
