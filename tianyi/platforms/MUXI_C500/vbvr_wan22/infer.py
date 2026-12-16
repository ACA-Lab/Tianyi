"""Generate VBVR-Wan2.2 clips with PyTorch attention on MetaX C500."""

from pathlib import Path

from tianyi.models.vbvr_wan22 import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        save_video=infer.export_to_video,
        image_conditioned=True,
    )
