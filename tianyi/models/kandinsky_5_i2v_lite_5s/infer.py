"""Generate five-second videos with Kandinsky 5.0 I2V Lite."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download, snapshot_download
from kandinsky import get_video_pipeline
from omegaconf import OmegaConf

from tianyi.models.video_diffusion import read_requests

AUTHOR_CONFIG = Path("/opt/tianyi/kandinsky-5/configs/k5_lite_i2v_5s_sft_sd.yaml")


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    weights = config["weights"]
    native = OmegaConf.load(AUTHOR_CONFIG)
    native.model.checkpoint_path = hf_hub_download(**weights["dit"])
    native.model.vae.checkpoint_path = snapshot_download(**weights["vae"])
    native.model.text_embedder.qwen.checkpoint_path = snapshot_download(
        **weights["qwen"]
    )
    native.model.text_embedder.clip.checkpoint_path = snapshot_download(
        **weights["clip"]
    )

    with TemporaryDirectory(prefix="kandinsky-") as directory:
        work = Path(directory)
        config_path = work / AUTHOR_CONFIG.name
        OmegaConf.save(native, config_path)
        pipeline = get_video_pipeline(
            device_map=dict.fromkeys(("dit", "vae", "text_embedder"), "cuda:0"),
            cache_dir=str(work / "cache"),
            conf_path=str(config_path),
            **config["pipeline"],
        )
        for request in requests:
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            pipeline(
                text=request["prompt"],
                image=str(request["image"]),
                seed=request["seed"],
                save_path=str(output),
                **config["sampling"],
            )


if __name__ == "__main__":
    main()
