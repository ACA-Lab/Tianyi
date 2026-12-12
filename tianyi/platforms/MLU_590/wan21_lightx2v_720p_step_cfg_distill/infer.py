"""Animate a reference image with the LightX2V Wan2.1 I2V adapter on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import encode_ffv1, run_image_workflow
from tianyi.models.wan21_lightx2v_720p_step_cfg_distill.infer import set_resolution
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    config["server_args"].extend(
        ("--base-directory", "/opt/tianyi/comfy-gguf", "--fp16-unet", "--bf16-vae")
    )
    headless_server(work, config)


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_image_workflow(
        models / "wan21_lightx2v_720p_step_cfg_distill",
        __doc__,
        image_node="4",
        prompt_node="5",
        copy_input=True,
        configure_input=set_resolution,
        prepare_adapter=prepare_server,
        seed_nodes=("10",),
        seed_field="seed",
        save_node="12",
        encode=encode_ffv1,
    )
