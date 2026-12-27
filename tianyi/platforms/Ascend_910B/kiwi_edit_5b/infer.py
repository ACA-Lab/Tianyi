"""Edit videos with Kiwi-Edit 5B on Ascend 910B."""

import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from diffusers import FlowMatchEulerDiscreteScheduler, WanTransformer3DModel
from imageio_ffmpeg import get_ffmpeg_exe
from transformers import AutoProcessor

from tianyi.models.kiwi_edit_5b.infer import main
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator


def load_pipeline(snapshot, device="npu:0"):
    model = Path(snapshot)
    sys.path.insert(0, str(model))
    import pipeline_kiwi_edit as kiwi
    from conditional_embedder import ConditionalEmbedder
    from mllm_encoder import MLLMEncoder
    from wan_video_vae import VAE

    # The published embedding computes frequencies in float64.
    embedding = kiwi.sinusoidal_embedding_1d

    def time_embedding(dim, position):
        return embedding(dim, position.cpu()).to(position.device)

    kiwi.sinusoidal_embedding_1d = time_embedding

    def component(cls, name):
        module, info = cls.from_pretrained(
            model / name,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            output_loading_info=True,
        )
        if any(info.values()):
            raise ValueError(f"Kiwi-Edit checkpoint mismatch for {name}: {info}")
        return module.eval()

    encoder = component(MLLMEncoder, "mllm_encoder")
    encoder._processor_path = str(model / "processor")
    pipe = kiwi.KiwiEditPipeline(
        transformer=component(WanTransformer3DModel, "transformer"),
        vae=component(VAE, "vae"),
        mllm_encoder=encoder,
        source_embedder=component(ConditionalEmbedder, "source_embedder"),
        ref_embedder=component(ConditionalEmbedder, "ref_embedder"),
        processor=AutoProcessor.from_pretrained(
            model / "processor", local_files_only=True
        ),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            model / "scheduler", local_files_only=True
        ),
    )
    pipe.to(device, dtype=torch.bfloat16)
    encoder._ensure_qwen_loaded()
    return pipe


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = torch.npu.conv.allow_hf32 = False
    with cpu_generator():
        main(load_pipeline=load_pipeline, ffmpeg=get_ffmpeg_exe())
