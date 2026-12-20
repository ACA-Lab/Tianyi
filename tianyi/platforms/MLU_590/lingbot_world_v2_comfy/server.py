"""Enable the workflow's asynchronous weight transfers on MLU590."""

from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.wan14b_t2v_fusionix_fp16.server import enable_mlu_streams


def prepare():
    from comfy import model_management

    enable_mlu_streams(model_management)


if __name__ == "__main__":
    run(prepare)
