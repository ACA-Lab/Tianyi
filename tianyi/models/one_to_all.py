"""Source and asset paths shared by the two native One-to-All runners."""

import os
from contextlib import contextmanager
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download


def wanpose_checkpoint():
    return (
        Path(
            snapshot_download(
                repo_id="Wan-AI/Wan2.2-Animate-14B",
                revision="cb93a225fbaf1ca100f54e79da8f994995b689b3",
                allow_patterns=[
                    "process_checkpoint/det/yolov10m.onnx",
                    "process_checkpoint/pose2d/vitpose_h_wholebody.onnx/*",
                ],
            )
        )
        / "process_checkpoint"
    )


@contextmanager
def pose_workdir():
    # The author preprocessor resolves the pose checkpoint relative to its working directory.
    with TemporaryDirectory() as work:
        root = Path(work)
        models = root / "pretrained_models"
        models.mkdir()
        (models / "process_checkpoint").symlink_to(
            wanpose_checkpoint(), target_is_directory=True
        )
        source = root / "video-generation"
        source.mkdir()
        previous = Path.cwd()
        os.chdir(source)
        try:
            yield
        finally:
            os.chdir(previous)


def run_author(author, config, tasks, output_dir):
    base = Path(snapshot_download(**config["base"]))
    checkpoint = snapshot_download(**config["checkpoint"])
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    author.model_path = str(base)
    author.vae_path = str(base / "vae")
    # Both author workers resolve their model architecture files from configs/.
    previous = Path.cwd()
    os.chdir(Path(author.__file__).parent)
    try:
        with TemporaryDirectory(dir=output_dir) as directory:
            author.output_base_dir = directory
            author.unified_worker(0, 1, tasks, checkpoint)
            for batch in Path(directory).iterdir():
                for path in batch.iterdir():
                    destination = output_dir / path.name
                    if path.is_dir():
                        copytree(path, destination, dirs_exist_ok=True)
                    else:
                        path.replace(destination)
    finally:
        os.chdir(previous)
