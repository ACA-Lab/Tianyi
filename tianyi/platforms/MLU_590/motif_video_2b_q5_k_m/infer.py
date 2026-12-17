"""Generate a Motif-Video 2B Q5_K_M clip on one MLU590."""

from pathlib import Path

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def main():
    prepare_runtime()

    from diffusers.models.attention_dispatch import attention_backend
    from diffusers.utils import export_to_video

    from tianyi.models.motif_video import load_pipeline

    config = (
        Path(__file__).resolve().parents[3] / "models/motif_video_2b_q5_k_m/config.json"
    )
    with attention_backend("native"):
        run_cli(
            load_pipeline,
            config,
            save_video=export_to_video,
            offload_device="mlu:0",
            generator_device="mlu:0",
        )


if __name__ == "__main__":
    main()
