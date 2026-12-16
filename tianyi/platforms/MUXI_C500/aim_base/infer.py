"""Sample ImageNet classes with AiM Base on MetaX C500."""

from pathlib import Path

import torch
from models.aim import AiM

from tianyi.models import aim_imagenet

from .decoder import install


class AiMC500(AiM):
    def init_1st_stage_model(self):
        vqvae = super().init_1st_stage_model()
        install(vqvae)
        return vqvae


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    aim_imagenet.AiM = AiMC500
    aim_imagenet.main(Path(aim_imagenet.__file__).parent / "aim_base/config.json")
