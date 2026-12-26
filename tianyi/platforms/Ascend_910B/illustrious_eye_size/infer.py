from tianyi.models.illustrious_eye_size.infer import load_pipeline
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.sdxl import main


def load(config, device):
    return load_pipeline(config, device=device, encoder_devices=(device, device))


if __name__ == "__main__":
    with fp32_attention():
        main("illustrious_eye_size", load)
