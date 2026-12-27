import torch

from tianyi.models.prunavaed.infer import SIZE as SIZE
from tianyi.models.prunavaed.infer import load_model as load_vae
from tianyi.models.prunavaed.infer import reconstruct as reconstruct
from tianyi.models.video_vae import main
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    use_fp32()
    return load_vae(device="npu:0")


if __name__ == "__main__":
    main(load_model, reconstruct, SIZE, backend=torch.npu)
