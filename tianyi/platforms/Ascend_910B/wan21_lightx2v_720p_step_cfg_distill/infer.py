"""Run Wan2.1 I2V 720p Step and CFG Distill on Ascend 910B."""

from tianyi.models.wan21_lightx2v_720p_step_cfg_distill.infer import set_resolution
from tianyi.platforms.Ascend_910B.comfy_wan import animate_with_lora, start_image


def prepare_image(row, graph, models):
    start_image(row, graph, models)
    set_resolution(graph, row)


if __name__ == "__main__":
    animate_with_lora("wan21_lightx2v_720p_step_cfg_distill", prepare_image)
