"""Generate flat-color animation with Wan2.1 on MetaX C500."""

import json
import os
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
from accelerate import cpu_offload
from huggingface_hub import hf_hub_download, snapshot_download
from wan.configs import WAN_CONFIGS
from wan.modules.model import WanModel
from wan.text2video import WanT2V
from wan.utils.utils import cache_video

from tianyi.models.remade_wan_t2v import cross_attention, merge_adapter, self_attention
from tianyi.models.video_diffusion import read_requests
from tianyi.models.wan_flat_color_v2.infer import format_prompt

MODELS = Path(__file__).resolve().parents[3] / "models"


def load_pipeline(checkpoint, adapter, image_pairs):
    load_model = WanModel.from_pretrained
    config = WAN_CONFIGS["t2v-14B"]

    def prepare_model(checkpoint_dir):
        model = load_model(checkpoint_dir)
        merge_adapter(model, adapter, image_pairs)
        model.to(dtype=config.param_dtype)
        for block in model.blocks:
            block.self_attn.forward = MethodType(self_attention, block.self_attn)
            block.cross_attn.forward = MethodType(cross_attention, block.cross_attn)
        cpu_offload(model, execution_device=torch.device("cuda"), offload_buffers=True)

        # The native sampler moves the transformer as a unit. Keep per-layer offload.
        def keep_offload(*args, **kwargs):
            return model

        model.to = model.cpu = keep_offload
        return model

    with patch.object(WanModel, "from_pretrained", staticmethod(prepare_model)):
        return WanT2V(
            config=config, checkpoint_dir=checkpoint, device_id=0, t5_cpu=True
        )


def main():
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    requests = read_requests(__doc__)
    config = json.loads((MODELS / "wan_flat_color_v2/config.json").read_text())
    base = json.loads((MODELS / "remade_wan_t2v.json").read_text())
    torch.set_num_threads(config.get("threads", 4))
    pipe = load_pipeline(
        snapshot_download(**base),
        hf_hub_download(**config["adapter"]),
        config["image_pairs"],
    )
    with torch.inference_mode():
        for row in requests:
            video = pipe.generate(
                format_prompt(row["prompt"]), seed=row["seed"], **config["sampling"]
            )
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            if (
                cache_video(
                    video[None],
                    save_file=str(output),
                    fps=config["fps"],
                    nrow=1,
                    normalize=True,
                    value_range=(-1, 1),
                )
                is None
            ):
                raise RuntimeError(f"Wan failed to encode {output}")


if __name__ == "__main__":
    main()
