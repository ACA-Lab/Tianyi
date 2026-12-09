"""Generate Krea Realtime Video clips on two MLU590 cards."""

import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.krea_realtime_video_fp8.infer import prepare_paths
from tianyi.models.video_diffusion import read_requests

AUTHOR = Path("/opt/tianyi/krea-realtime")
CONFIG = (
    Path(__file__).resolve().parents[3] / "models/krea_realtime_video_fp8/config.json"
)


def main():
    requests = read_requests(__doc__)
    for row in requests:
        row["output"] = Path(row["output"]).resolve()
    for name in ("TMPDIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        Path(os.environ[name]).mkdir(parents=True, exist_ok=True)

    import torch
    import torchvision.io
    from krea_video_writer import write_video
    from omegaconf import OmegaConf

    from tianyi.platforms.MLU_590.precision import set_precision

    from .placement import shard

    torchvision.io.write_video = write_video
    set_precision()
    torch.set_num_threads(8)
    torch.mlu.set_device(0)
    config = json.loads(CONFIG.read_text())
    cache = Path(os.environ["HF_HOME"])
    with TemporaryDirectory(dir=cache) as scratch:
        work = Path(scratch)
        checkpoint = prepare_paths(work, config)
        os.environ["MODEL_FOLDER"] = scratch
        os.environ["KREA_TEXT_DEVICE"] = "mlu:1"
        os.chdir(AUTHOR)
        sys.path.insert(0, str(AUTHOR))
        from release_server import GenerateParams, load_all, load_merge_config
        from sample import sample_videos

        settings = load_merge_config("configs/self_forcing_server_14b.yaml")
        settings.checkpoint_path = checkpoint
        settings.enable_fp8 = False
        settings_path = work / "config.yaml"
        OmegaConf.save(settings, settings_path)
        models = load_all(settings)
        shard(models)
        for index, request in enumerate(requests):
            prompt = request["prompt"]
            output = request["output"]
            output.parent.mkdir(parents=True, exist_ok=True)
            params = GenerateParams(
                prompt=prompt, seed=request["seed"], **config["sampling"]
            )
            videos = sample_videos(
                [prompt],
                config_path=str(settings_path),
                output_dir=str(work / str(index)),
                params=params,
                models=models,
                save_videos=True,
                fps=config["fps"],
            )
            clip = videos[0]
            if clip["num_frames"] != 102:
                raise ValueError(
                    f"Expected 102 Krea video frames, got {clip['num_frames']}"
                )
            shutil.move(clip["video_path"], output)


if __name__ == "__main__":
    main()
