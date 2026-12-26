from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.qwen_quanto import load_pipeline as load_quanto_pipeline
from tianyi.platforms.Ascend_910B.noise import normal_block
from tianyi.platforms.Ascend_910B.quanto import materialize
from tianyi.platforms.Ascend_910B.qwen_image import StagedPipeline, main


class RealismPipeline(StagedPipeline):
    def prepare_latents(
        self,
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        if self.encoding or latents is not None:
            return super().prepare_latents(
                batch_size,
                num_channels_latents,
                height,
                width,
                dtype,
                device,
                generator,
                latents,
            )
        height //= self.vae_scale_factor
        width //= self.vae_scale_factor
        shape = (batch_size, 1, num_channels_latents, height, width)
        noise = normal_block(generator.initial_seed(), shape, 0)
        tensor = torch.from_numpy(noise).to(dtype).to(device)
        return self._pack_latents(
            tensor, batch_size, num_channels_latents, height, width
        )


def load_pipeline(config):
    base = snapshot_download(**config["base"])
    pipe = load_quanto_pipeline(base, RealismPipeline)
    materialize(pipe.text_encoder)
    materialize(pipe.transformer)
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="lora"
    )
    config["sampling"]["generator_device"] = "cpu"
    return pipe


if __name__ == "__main__":
    main("qwen_image_realism", load_pipeline)
