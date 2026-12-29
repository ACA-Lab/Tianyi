"""Action-conditioned, one-chunk Open-H inference on Ascend 910B."""

import random

import numpy as np
import torch
from cosmos_predict2._src.predict2.models.fm_solvers_unipc import (
    FlowUniPCMultistepScheduler,
)
from torchvision.transforms.functional import to_tensor

from tianyi.platforms.Ascend_910B.device import use_fp32

from .instruction import encode_instruction
from .model import VideoTokenizer, load_dit


class ActionVideo2WorldInference:
    def __init__(
        self, experiment_name, ckpt_path, s3_credential_path, context_parallel_size=1
    ):
        if context_parallel_size != 1:
            raise ValueError("Open-H runs on one NPU")
        use_fp32()
        self.device = torch.device("npu:0")

        # Cosmos resets the loader seed to zero. Each episode seeds its noise separately.
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        with torch.random.fork_rng(devices=[]):
            self.text = encode_instruction().to(self.device)
        self.tokenizer = VideoTokenizer(self.device)
        self.net = load_dit(ckpt_path, self.device)

    def step_inference(
        self, img_array, action, guidance, seed, num_latent_conditional_frames
    ):
        if guidance != 0 or num_latent_conditional_frames != 1:
            raise ValueError("Open-H uses one observed frame and zero guidance")

        image = to_tensor(img_array).unsqueeze(0)
        video = torch.cat([image, torch.zeros_like(image).repeat(12, 1, 1, 1)])
        video = (video * 255).byte()[None].permute(0, 2, 1, 3, 4)
        video = video.to(self.device, torch.bfloat16) / 127.5 - 1
        fps = torch.randint(16, 32, (1,)).to(self.device, torch.bfloat16)
        latents = self.tokenizer.encode(video).contiguous().float().cpu()
        mask = torch.zeros(1, 1, *latents.shape[2:])
        mask[:, :, 0] = 1
        conditioning = (
            self.text,
            mask.to(self.device),
            fps,
            torch.zeros(1, 1, 288, 512, device=self.device, dtype=torch.bfloat16),
        )
        actions = torch.from_numpy(action).to(self.device, torch.bfloat16)[None]

        # Cosmos uses NumPy noise across devices. Keep the UniPC updates in CPU FP32.
        rng = np.random.RandomState(seed)
        noise = torch.from_numpy(rng.standard_normal(latents.shape).astype(np.float32))
        generator = torch.Generator().manual_seed(seed)
        scheduler = FlowUniPCMultistepScheduler(
            num_train_timesteps=1000, shift=1, use_dynamic_shifting=False
        )
        scheduler.set_timesteps(35, device="cpu", shift=5.0, use_kerras_sigma=True)

        sample = noise
        for timestep in scheduler.timesteps:
            inputs = latents * mask + sample * (1 - mask)
            prediction = self.net(
                inputs.to(self.device, torch.bfloat16),
                timestep.view(1, 1).to(self.device),
                *conditioning,
                action=actions,
            )
            velocity = (noise - latents) * mask + prediction.float().cpu() * (1 - mask)
            sample = scheduler.step(
                velocity.unsqueeze(0),
                timestep,
                sample[0].unsqueeze(0),
                return_dict=False,
                generator=generator,
            )[0].squeeze(0)

        decoded = self.tokenizer.decode(sample.to(self.device)).cpu()
        frames = (((decoded + 1) / 2)[0].clamp(0, 1) * 255).byte()
        frames = frames.permute(1, 2, 3, 0).numpy()
        return frames[-1], frames

    def cleanup(self):
        del self.net, self.tokenizer, self.text
