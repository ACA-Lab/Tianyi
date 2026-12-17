"""Generate HunyuanVideo-tuxemons clips on MetaX C500."""

from pathlib import Path

from tianyi.models.hunyuanvideo_tuxemons import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_hunyuanvideo,
        Path(infer.__file__).with_name("config.json"),
        infer.export_to_video,
    )
