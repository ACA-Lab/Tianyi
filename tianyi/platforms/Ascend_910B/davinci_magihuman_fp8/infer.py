"""MagiHuman T2V with NPU transformer blocks and CPU encoders and decoders."""

from pathlib import Path
from unittest.mock import patch

import torch
from inference.common import parse_config
from inference.infra.distributed.parallel_state import initialize_model_parallel
from inference.model.sa_audio import SAAudioFeatureExtractor
from inference.model.turbo_vaed import get_turbo_vaed
from inference.pipeline import MagiPipeline, scheduler_unipc
from inference.pipeline.data_proxy import MagiDataProxy
from inference.pipeline.prompt_process import get_padded_t5_gemma_embedding
from inference.pipeline.video_generate import MagiEvaluator
from inference.pipeline.video_process import resample_audio_sinc

from tianyi.models.davinci_magihuman_fp8 import infer
from tianyi.platforms.Ascend_910B.davinci_magihuman_fp8.dit import load_dit
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


class Evaluator(MagiEvaluator):
    def __init__(self, model, config):
        self.model = model
        self.sr_model = None
        self.config = config
        self.device = "cpu"
        self.dtype = torch.bfloat16
        self.data_proxy = MagiDataProxy(config.data_proxy_config)
        self.sr_video_txt_guidance_scale = config.sr_video_txt_guidance_scale
        self.video_txt_guidance_scale = config.video_txt_guidance_scale
        self.audio_txt_guidance_scale = config.audio_txt_guidance_scale
        self.use_cfg_trick = config.use_cfg_trick
        self.cfg_trick_start_frame = config.cfg_trick_start_frame
        self.cfg_trick_value = config.cfg_trick_value
        self.shift = config.shift
        self.fps = config.fps
        self.turbo_vae = get_turbo_vaed(
            config.student_config_path,
            config.student_ckpt_path,
            self.device,
            self.dtype,
        )
        self.audio_vae = SAAudioFeatureExtractor(self.device, config.audio_model_path)
        self.audio_vae.vae_model.eval()

    @torch.inference_mode()
    def evaluate(
        self,
        prompt,
        image,
        audio,
        *,
        seconds,
        br_width,
        br_height,
        br_num_inference_steps,
        **kwargs,
    ):
        context, length = get_padded_t5_gemma_embedding(
            prompt,
            self.config.txt_model_path,
            self.device,
            self.dtype,
            self.config.t5_gemma_target_length,
        )

        # The audio, video and UniPC draws share a single stream seeded by run_offline.
        noise = PhiloxNoise(torch.initial_seed())

        def draw(shape, *, device, dtype, generator=None):
            return noise(shape, device=device, dtype=dtype)

        frames = seconds * self.fps + 1
        t, h, w = self.config.vae_stride
        shape = (
            1,
            self.config.z_dim,
            (frames - 1) // t + 1,
            br_height // h,
            br_width // w,
        )
        latent_audio = draw((1, frames, 64), device=self.device, dtype=torch.float32)
        latent_video = draw(shape, device=self.device, dtype=torch.float32)
        with patch.object(scheduler_unipc, "randn_tensor", draw):
            video, audio = self.evaluate_with_latent(
                context[:, :length].contiguous(),
                length,
                None,
                latent_video,
                latent_audio,
                br_num_inference_steps,
            )

        frames = self.decode_video(video.contiguous())[0]
        waveform = self.audio_vae.decode(audio.contiguous().squeeze(0).T)
        return frames, resample_audio_sinc(waveform.squeeze(0).T.numpy(), 441 / 512)


class Pipeline(MagiPipeline):
    def __init__(self, model, config):
        self.evaluation_config = config
        self.evaluator = Evaluator(model, config)


def load_pipeline():
    use_fp32()
    torch.distributed.init_process_group(
        "gloo", init_method=(Path.cwd() / "gloo").as_uri(), rank=0, world_size=1
    )
    initialize_model_parallel()
    config = parse_config()
    return Pipeline(load_dit(config, "npu:0"), config.evaluation_config)


if __name__ == "__main__":
    infer.main(loader=load_pipeline)
