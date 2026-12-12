"""Generate images with Cosmos Predict2 14B using the archived evaluation recipe."""

from pathlib import Path

import torch
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from diffusers import (
    AutoencoderKLWan,
    Cosmos2TextToImagePipeline,
    CosmosTransformer3DModel,
    FlowMatchEulerDiscreteScheduler,
)
from transformers import T5EncoderModel, T5TokenizerFast

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


class ArchivedBenchmarkChecker(torch.nn.Module):
    """The original offline recipe passes text and frames through unchanged."""

    @staticmethod
    def check_text_safety(prompt):
        return True

    @staticmethod
    def check_video_safety(frames):
        return frames


class TwoGPUCosmosPipeline(Cosmos2TextToImagePipeline):
    @property
    def _execution_device(self):
        return self.transformer.device


def load_pipeline(config, *, device="cuda:0", text_device="cuda:1"):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    snapshot = download_files(**config["checkpoint"])
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    transformer = CosmosTransformer3DModel.from_pretrained(
        snapshot / "transformer", **options
    )
    vae = AutoencoderKLWan.from_pretrained(snapshot / "vae", **options)
    text_encoder = T5EncoderModel.from_pretrained(snapshot / "text_encoder", **options)
    transformer.to(device)
    vae.to(device=device, dtype=torch.float32)
    vae.enable_tiling()
    vae.enable_slicing()
    text_encoder.to(device=text_device, dtype=torch.float16)
    add_hook_to_module(
        text_encoder,
        AlignDevicesHook(execution_device=text_device, io_same_device=True),
    )
    return TwoGPUCosmosPipeline(
        transformer=transformer,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=T5TokenizerFast.from_pretrained(
            snapshot / "tokenizer", local_files_only=True
        ),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            snapshot / "scheduler", local_files_only=True
        ),
        safety_checker=ArchivedBenchmarkChecker(),
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
