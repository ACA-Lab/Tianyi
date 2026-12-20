"""Run LingBot World with the publisher's NF4 experts on one MLU590."""

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download

from tianyi.models.lingbot_world_base_cam_nf4.infer import main
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan_rotary import phases
from tianyi.platforms.MLU_590.wan_rotary_stream import streamed_rotation


def load_pipeline(checkpoint):
    root = Path(snapshot_download(**checkpoint))
    with TemporaryDirectory() as directory:
        source = Path(directory)
        for path in root.rglob("*.py"):
            target = source / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        patch = Path(__file__).with_name("lingbot.patch")
        subprocess.run(
            ["patch", "--fuzz=0", "-p1", "-i", patch], cwd=source, check=True
        )
        sys.path.insert(0, directory)
        from generate_prequant import WanI2V_PreQuant
        from wan.modules import model

        rotate = streamed_rotation()

        def rope_apply(x, grid_sizes, freqs):
            (grid,) = grid_sizes.tolist()
            return rotate(x.float().contiguous(), phases(freqs, *grid), 4096)

        model.rope_apply = rope_apply
        return WanI2V_PreQuant(checkpoint_dir=str(root), t5_cpu=True)


if __name__ == "__main__":
    set_precision()
    torch.set_num_threads(8)
    main(load_pipeline)
