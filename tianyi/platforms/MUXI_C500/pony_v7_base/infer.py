"""Generate images with Pony V7 Base on MetaX C500."""

import runpy
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models import comfy_video

if __name__ == "__main__":
    with TemporaryDirectory() as work:
        core = shutil.copytree(comfy_video.COMFY, Path(work) / "ComfyUI")
        patch = Path(__file__).with_name("pony.patch")
        subprocess.run(["patch", "-p1", "--fuzz=0", "-i", patch], cwd=core, check=True)
        comfy_video.COMFY = core
        runpy.run_module("tianyi.models.pony_v7_base.infer", run_name="__main__")
