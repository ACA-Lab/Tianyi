"""Stage downloaded checkpoint components for the HunyuanVideo 1.5 CLI."""

from pathlib import Path

from huggingface_hub import snapshot_download

from tianyi.models.modelscope_files import download_files

AUTHOR = Path("/opt/tianyi/hunyuan-video15")


def prepare_assets(checkpoints, root):
    for checkpoint in checkpoints:
        download = checkpoint["download"]
        source = Path(
            download_files(**download)
            if "files" in download
            else snapshot_download(**download)
        )
        for destination, relative in checkpoint["links"].items():
            path = root / destination
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to((source / relative).absolute(), target_is_directory=True)
