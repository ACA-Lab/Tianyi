"""Generate four-step clips with the native T2V-Turbo ModelScope sampler."""

import json
import subprocess
import sys
from pathlib import Path

import torch
from diffusers import AutoencoderKL
from diffusers.models.attention import BasicTransformerBlock
from diffusers.models.attention_processor import AttnProcessor2_0
from diffusers.utils import export_to_video
from huggingface_hub import hf_hub_download, snapshot_download
from model_scope.unet_3d_condition import UNet3DConditionModel
from PIL import Image
from pipeline.t2v_turbo_ms_pipeline import T2VTurboMSPipeline
from scheduler.t2v_turbo_scheduler import T2VTurboScheduler
from transformers import CLIPTextModel, CLIPTokenizer
from utils.lora import collapse_lora, monkeypatch_remove_lora
from utils.lora_handler import LoraHandler

from tianyi.models.video_diffusion import read_requests

MODEL = Path(__file__).resolve().parent


def load_pipeline(base, adapter, device="cuda"):
    dtype = torch.float16
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        base, subfolder="text_encoder", variant="fp16", torch_dtype=dtype
    )
    vae = AutoencoderKL.from_pretrained(
        base, subfolder="vae", variant="fp16", torch_dtype=dtype
    )
    teacher = UNet3DConditionModel.from_pretrained(
        base, subfolder="unet", variant="fp16", torch_dtype=dtype
    )
    unet = UNet3DConditionModel.from_config(teacher.config, time_cond_proj_dim=256)
    unet.load_state_dict(teacher.state_dict(), strict=False)
    del teacher
    for module in unet.modules():
        if isinstance(module, torch.nn.ModuleList):
            for block in module:
                if isinstance(block, BasicTransformerBlock):
                    block.attn1.set_processor(AttnProcessor2_0())
                    block.attn2.set_processor(AttnProcessor2_0())

    lora = LoraHandler(version="cloneofsimo", use_unet_lora=True, save_for_webui=True)
    modules = lora.unet_replace_modules
    lora.add_lora_to_model(True, unet, modules, lora_path=adapter, dropout=0.1, r=32)
    collapse_lora(unet, modules)
    monkeypatch_remove_lora(unet)
    unet.to(dtype=dtype).eval()

    pipeline = T2VTurboMSPipeline(
        unet=unet,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        scheduler=T2VTurboScheduler(),
    )
    return pipeline.to(device, torch_dtype=dtype)


@torch.inference_mode()
def generate(pipeline, request, sampling, fps):
    torch.manual_seed(request["seed"])
    video = pipeline(prompt=request["prompt"], **sampling)[0]
    frames = video.float().cpu().clamp(-1, 1).permute(1, 2, 3, 0)
    pixels = ((frames + 1) * 127.5).to(torch.uint8).numpy()
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    export_to_video([Image.fromarray(frame) for frame in pixels], str(output), fps=fps)


def main(*, device="cuda", module="tianyi.models.t2v_turbo_ms.infer"):
    requests = read_requests(__doc__)
    if len(requests) > 1:
        # The author CLI initializes the time projection once per clip.
        for row in requests:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    module,
                    "--prompt",
                    row["prompt"],
                    "--seed",
                    str(row["seed"]),
                    "--output",
                    str(row["output"]),
                ],
                check=True,
            )
        return
    config = json.loads((MODEL / "config.json").read_text())
    base = snapshot_download(**config["base"])
    adapter = hf_hub_download(**config["lora"])
    pipeline = load_pipeline(base, adapter, device)
    generate(pipeline, requests[0], config["sampling"], config["fps"])


if __name__ == "__main__":
    main()
