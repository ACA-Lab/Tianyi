import torch
from wan_vae import WanVAE

from tianyi.models.video_vae import main
from tianyi.models.wan21_vae.infer import SIZE as SIZE
from tianyi.models.wan21_vae.infer import load_model as load_vae
from tianyi.models.wan21_vae.infer import reconstruct as reconstruct
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    use_fp32()
    return load_vae(device="npu:0", vae_class=WanVAE)


if __name__ == "__main__":
    main(load_model, reconstruct, SIZE, backend=torch.npu)
