"""Generate images with TwinFlow Qwen-Image."""

from pathlib import Path

import torch
from diffusers_patch.qwen_image.modeling_qwen_image import QwenImage

from tianyi.models.twinflow import run


class OffloadedQwenImage(QwenImage):
    """Keep the prompt attention mask and embeddings on the sampler's GPU."""

    prompt_device = "cuda:0"

    def encode_prompt(self, prompt, do_cfg=True):
        prompts = (
            tuple(prompt) + ("Generate an image.",) * len(prompt) if do_cfg else prompt
        )
        embeds, mask = self.model.encode_prompt(
            prompt=prompts,
            device=self.device,
            num_images_per_prompt=1,
            max_sequence_length=self.max_sequence_length,
        )
        if mask is None:
            mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
        embeds = embeds.to(dtype=self.imgs_dtype, device=self.prompt_device)
        mask = mask.to(dtype=self.imgs_dtype, device=self.prompt_device)
        if do_cfg:
            positive, negative = embeds.chunk(2)
            positive_mask, negative_mask = mask.chunk(2)
            return positive, positive_mask, negative, negative_mask
        return embeds, mask, None, None


def load_model(snapshot):
    model = OffloadedQwenImage(str(snapshot), aux_time_embed=True, device="cpu")
    model.model.enable_model_cpu_offload(gpu_id=0)
    return model


if __name__ == "__main__":
    run(load_model, Path(__file__).with_name("config.json"), __doc__, float_output=True)
