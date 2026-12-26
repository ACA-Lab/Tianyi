"""Run Aisha Wan 2.2 Doggy Style on MLU590."""

from tianyi.models.video_diffusion import write_rounded_video
from tianyi.platforms.MLU_590.wan_modelopt import run


def load_pipeline(config):
    from tianyi.models.wan22_dual_lora import load_pipeline as load_wan

    return load_wan(config)


if __name__ == "__main__":
    run(
        "aisha_wan22_doggy_style",
        load_pipeline,
        image_conditioned=True,
        save_video=write_rounded_video,
    )
