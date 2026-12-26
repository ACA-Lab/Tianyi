from tianyi.models.sr_cli import main
from tianyi.platforms.Ascend_910B.spandrel_sr import load, upscale


def load_model():
    return load("animesharp_v4_x2", raw_network=False)


if __name__ == "__main__":
    main(load_model, upscale)
