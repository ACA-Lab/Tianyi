"""Generate an RGB image and a depth map with LDM3D on MLU590."""

from tianyi.models.ldm3d import infer
from tianyi.platforms.MLU_590.precision import set_precision


def load_model():
    set_precision()
    return infer.load_model(device="mlu:0")


if __name__ == "__main__":
    infer.run_cli(__doc__, load_model, infer.generate)
