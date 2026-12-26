"""Generate 480p videos with the four-step BF16 HunyuanVideo 1.5 checkpoint."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
from lightx2v import LightX2VPipeline

from tianyi.models.hunyuan_video15 import prepare_assets
from tianyi.models.video_diffusion import read_requests


def main(*, attention=None):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    if attention is not None:
        config["sampling"]["attn_mode"] = attention
    with TemporaryDirectory(prefix="lightx2v-hunyuan15-") as directory:
        # The native ByT5 loader reads its mapper tensors from the publisher's base transformer.
        prepare_assets(config["checkpoints"], Path(directory))
        pipe = LightX2VPipeline(
            model_path=directory,
            model_cls="hunyuan_video_1.5",
            transformer_model_name="480p_t2v",
            task="t2v",
            dit_original_ckpt=hf_hub_download(**config["distilled"]),
        )
        pipe.enable_offload(**config["offload"])
        pipe.create_generator(**config["sampling"])
        for request in requests:
            output = Path(request["output"]).resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            pipe.generate(
                seed=request["seed"],
                prompt=request["prompt"],
                save_result_path=str(output),
            )


if __name__ == "__main__":
    main()
