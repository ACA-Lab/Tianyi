"""Generate a VBVR-Wan2.2 clip on MLU590."""

from pathlib import Path

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()

    from diffusers.utils import export_to_video

    from tianyi.models.vbvr_wan22.infer import load_pipeline

    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3] / "models/vbvr_wan22/config.json",
        save_video=export_to_video,
        image_conditioned=True,
        offload_device="mlu:0",
    )
