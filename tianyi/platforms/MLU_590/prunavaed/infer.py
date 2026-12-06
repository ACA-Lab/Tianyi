"""Reconstruct nine frames with the PrunaVAED decoder on MLU590."""

from tianyi.models.prunavaed import infer
from tianyi.models.prunavaed.infer import SIZE, reconstruct
from tianyi.models.video_vae import main
from tianyi.platforms.MLU_590.precision import set_precision

__all__ = ["load_model", "reconstruct", "SIZE"]


def load_model():
    set_precision()
    return infer.load_model(device="mlu:0")


if __name__ == "__main__":
    main(load_model, reconstruct, SIZE, device="mlu")
