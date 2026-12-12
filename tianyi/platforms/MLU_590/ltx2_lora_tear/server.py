"""Stage Gemma on CPU before ComfyUI moves it to MLU590 for encoding."""

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def initial_device(load_device, offload_device, model_size=0):
    return offload_device


def prepare_tear():
    from comfy import model_management

    model_management.text_encoder_initial_device = initial_device


if __name__ == "__main__":
    run(prepare_tear)
