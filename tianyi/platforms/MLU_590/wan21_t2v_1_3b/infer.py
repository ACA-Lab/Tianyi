"""Generate Wan2.1 videos on MLU590 with Qwen2.5-14B prompt expansion."""

import json
import sys
from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    # Select the PyTorch attention used by the MLU run.
    for backend in ("deepspeed", "transformer_engine", "xformers", "flash_attn"):
        sys.modules[backend] = None

    import numpy as np
    import torch
    from diffusers.schedulers.scheduling_unipc_multistep_wan21 import (
        UniPCMultistepScheduler,
    )
    from diffusers.utils import export_to_video
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from tianyi.models.video_diffusion import read_requests
    from tianyi.models.wan21_t2v_1_3b.infer import expand_prompt
    from tianyi.models.wan_text_to_video import load_pipeline

    requests = read_requests(__doc__)
    root = Path(__file__).resolve().parents[3] / "models/wan21_t2v_1_3b"
    config = json.loads((root / "config.json").read_text())
    system_prompt = (root / "system_prompt.txt").read_text().removesuffix("\n")
    set_precision()
    torch.set_num_threads(8)
    checkpoint = snapshot_download(**config["prompt_expander"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    prompt_model = AutoModelForCausalLM.from_pretrained(
        checkpoint, torch_dtype="auto", device_map="cpu"
    )
    torch.set_num_threads(4)
    pipe = load_pipeline(config, use_safetensors=True).to("mlu:0")
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    for row in requests:
        with torch.no_grad():
            prompt = expand_prompt(
                prompt_model,
                tokenizer,
                system_prompt,
                row["prompt"],
                row["seed"],
                device="mlu:0",
                offload=False,
            )
        generator = torch.Generator("cpu").manual_seed(row["seed"])
        with torch.inference_mode():
            frames = pipe(
                prompt=prompt, generator=generator, **config["sampling"]
            ).frames[0]
        images = [Image.fromarray(frame) for frame in (frames * 255).astype(np.uint8)]
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(images, str(output), fps=config["fps"])


if __name__ == "__main__":
    main()
