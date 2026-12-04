"""Generate with the four-step T2V-Turbo VideoCrafter2 pipeline."""

import json
import os
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from pipeline.t2v_turbo_vc2_pipeline import T2VTurboVC2Pipeline
from scheduler.t2v_turbo_scheduler import T2VTurboScheduler
from utils.lora import collapse_lora, monkeypatch_remove_lora
from utils.lora_handler import LoraHandler
from utils.utils import instantiate_from_config

from tianyi.models.video_diffusion import read_requests, write_truncated_video

MODEL = Path(__file__).resolve().parent


def load_pipeline(config):
    source = Path(os.environ["T2V_TURBO_SOURCE"])
    model_config = OmegaConf.load(source / "configs/inference_t2v_512_v2.0.yaml").model
    base = hf_hub_download(**config["base"])
    adapter = hf_hub_download(**config["lora"])

    torch.manual_seed(946)
    model = instantiate_from_config(model_config)
    state = torch.load(base, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state))
    del state

    unet_config = model_config.params.unet_config
    unet_config.params.use_checkpoint = False
    unet_config.params.time_cond_proj_dim = 256
    unet = instantiate_from_config(unet_config)
    unet.load_state_dict(model.model.diffusion_model.state_dict(), strict=False)
    modules = ["UNetModel"]
    lora = LoraHandler(
        version="cloneofsimo",
        use_unet_lora=True,
        save_for_webui=True,
        unet_replace_modules=modules,
    )
    lora.add_lora_to_model(True, unet, modules, lora_path=adapter, dropout=0.1, r=64)
    collapse_lora(unet, modules)
    monkeypatch_remove_lora(unet)
    model.model.diffusion_model = unet.eval()

    scheduler = T2VTurboScheduler(
        linear_start=model_config.params.linear_start,
        linear_end=model_config.params.linear_end,
    )
    pipeline = T2VTurboVC2Pipeline(model, scheduler, model_config)
    for component in (pipeline.unet, pipeline.text_encoder, pipeline.vae):
        component.to("cuda", dtype=torch.bfloat16)
    pipeline.unet.dtype = torch.bfloat16
    return pipeline.to("cuda", dtype=torch.bfloat16)


@torch.inference_mode()
def generate(pipeline, requests, sampling):
    for request in requests:
        video = pipeline(
            prompt=request["prompt"],
            generator=torch.Generator(device="cpu").manual_seed(request["seed"]),
            **sampling,
        )[0]
        frames = video.detach().float().cpu().permute(1, 2, 3, 0).numpy()
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_truncated_video(
            (frames.clip(-1.0, 1.0) + 1.0) / 2.0, output, sampling["fps"]
        )


def main():
    requests = read_requests(__doc__)
    config = json.loads((MODEL / "config.json").read_text())
    generate(load_pipeline(config), requests, config["sampling"])


if __name__ == "__main__":
    main()
