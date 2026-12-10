"""Generate Hummingbird T2V clips on MetaX C500."""

import importlib.util
import sys
from copy import deepcopy
from pathlib import Path

import torch
from diffusers import utils as diffusers_utils
from transformers import utils as transformers_utils
from transformers.utils import import_utils


def load_model(load, revision):
    pipeline = load(revision)
    # The accepted run encodes prompts on CPU after rounding the OpenCLIP weights to FP16.
    encoder = deepcopy(pipeline.text_encoder).cpu().half().float()
    encoder.device = "cpu"
    encoder.eval()

    # The accepted run keeps the checkpoint weights in FP32 under CUDA autocast.
    pipeline.pretrained_t2v.to(device="cuda")
    pipeline.text_encoder.device = "cuda"
    native_encode = pipeline._encode_prompt

    def encode(prompt, device, num_videos_per_prompt, prompt_embeds):
        native_encode(prompt, device, num_videos_per_prompt, prompt_embeds)
        with torch.inference_mode():
            return encoder(prompt).to(device=device)

    pipeline._encode_prompt = encode
    return pipeline


def video_writer():
    name = "torchvision.io.hummingbird_video"
    source = Path("/opt/tianyi/hummingbird/torchvision_video.py")
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.write_video


def main():
    diffusers_utils.is_flash_attn_available = lambda: False
    transformers_utils.is_flash_attn_2_available = lambda: False
    import_utils.is_flash_attn_2_available = lambda: False

    from tianyi.models.amd_hummingbird_t2v import infer

    native_load = infer.load_model
    infer.load_model = lambda revision: load_model(native_load, revision)
    infer.write_video = video_writer()
    infer.main()


if __name__ == "__main__":
    main()
