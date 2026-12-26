from tianyi.models.sr_cli import main
from tianyi.platforms.Ascend_910B.qai_realesrgan import load, upscale


def load_model():
    return load("qai_realesrgan_x4plus")


if __name__ == "__main__":
    main(load_model, upscale)
