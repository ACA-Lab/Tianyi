"""Generate videos with native SANA-Video 2B 480p on MLU590."""

from pathlib import Path

from tianyi.models.sana_video_native import run_cli

if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/sana_video_2b_480p_native/config.json"
    )
    run_cli(
        config,
        __doc__,
        source_dir=Path("/opt/tianyi/sana-video-native"),
        launcher=("-m", "tianyi.platforms.MLU_590.sana_video_2b_480p_native.author"),
    )
