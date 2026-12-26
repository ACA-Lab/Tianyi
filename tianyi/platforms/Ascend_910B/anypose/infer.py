from functools import partial

import torch
from diffusers.pipelines.qwenimage import pipeline_qwenimage_edit_plus

from tianyi.models.anypose.infer import create_pipeline
from tianyi.models.qwen_edit_lora import edit_rgb_pair
from tianyi.platforms.Ascend_910B.noise import normal_block
from tianyi.platforms.Ascend_910B.qwen_edit import StagedEditPipeline, run_staged


def initial_noise(shape, generator, device, dtype):
    noise = normal_block(generator.initial_seed(), shape, 0)
    return torch.from_numpy(noise).to(dtype).to(device)


if __name__ == "__main__":
    pipeline_qwenimage_edit_plus.randn_tensor = initial_noise
    loader = partial(create_pipeline, pipeline_class=StagedEditPipeline)
    run_staged("anypose", loader, edit_rgb_pair, image_count=2)
