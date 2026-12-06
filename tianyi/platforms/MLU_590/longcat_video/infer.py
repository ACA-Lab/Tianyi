"""Generate 480p LongCat-Video clips on one MLU590."""

import json
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download
from longcat_video.modules.autoencoder_kl_wan import AutoencoderKLWan
from longcat_video.modules.longcat_video_dit import LongCatVideoTransformer3DModel
from longcat_video.modules.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from longcat_video.pipeline_longcat_video import LongCatVideoPipeline
from safetensors import safe_open
from torchvision.io import write_video
from transformers import AutoTokenizer, UMT5EncoderModel

from tianyi.models.video_diffusion import read_requests


@torch.no_grad()
def restore_fp32_weights(dit, checkpoint):
    # MLU runs the author's FP32 autocast regions with explicit FP32 weights.
    dit.t_embedder.float()
    dit.final_layer.adaLN_modulation.float()
    for block in dit.blocks:
        block.adaLN_modulation.float()
    parameters = {
        name: param
        for name, param in dit.named_parameters()
        if param.dtype == torch.float32
    }
    for shard in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as source:
            for name in parameters.keys() & source.keys():
                parameters.pop(name).copy_(source.get_tensor(name))
    if parameters:
        raise ValueError(f"Missing LongCat-Video FP32 weights: {sorted(parameters)}")


def load_pipeline(config):
    root = Path(snapshot_download(**config["checkpoint"]))
    weights = {"torch_dtype": torch.bfloat16, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(
        root, subfolder="tokenizer", local_files_only=True
    )
    text = UMT5EncoderModel.from_pretrained(root, subfolder="text_encoder", **weights)
    vae = AutoencoderKLWan.from_pretrained(root, subfolder="vae", **weights)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        root, subfolder="scheduler", local_files_only=True
    )
    dit = LongCatVideoTransformer3DModel.from_pretrained(
        root, subfolder="dit", cp_split_hw=[1, 1], **weights
    )
    restore_fp32_weights(dit, root / "dit")
    return LongCatVideoPipeline(
        tokenizer, text.eval(), vae.eval(), scheduler, dit.eval()
    ).to(torch.device("mlu:0"))


def main():
    requests = read_requests(__doc__)
    models = Path(__file__).resolve().parents[3] / "models"
    config = json.loads((models / "longcat_video/config.json").read_text())
    torch.set_num_threads(16)
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = False
    pipe = load_pipeline(config)
    for request in requests:
        generator = torch.Generator(device="mlu:0").manual_seed(request["seed"])
        with torch.inference_mode():
            frames = pipe.generate_t2v(
                prompt=request["prompt"], generator=generator, **config["sampling"]
            )[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        pixels = (torch.from_numpy(frames) * 255).clamp(0, 255).to(torch.uint8)
        write_video(
            str(output),
            pixels,
            fps=config["fps"],
            video_codec="libx264",
            options={"crf": "18"},
        )


if __name__ == "__main__":
    main()
