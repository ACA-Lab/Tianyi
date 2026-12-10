"""Generate images with TwinFlow Qwen-Image on MLU590."""

from pathlib import Path

import torch

DEVICE = "mlu:0"


def install_rotary(legacy):
    original_rotate = legacy.apply_rotary_emb_qwen
    original_frequencies = legacy.QwenEmbedRope.forward

    def rotate(x, freqs_cis, use_real=True, use_real_unbind_dim=-1):
        if use_real or torch.is_complex(freqs_cis):
            return original_rotate(x, freqs_cis, use_real, use_real_unbind_dim)
        real, imag = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
        cosine, sine = freqs_cis.unsqueeze(1).unbind(-1)
        return (
            torch.stack(
                (real * cosine - imag * sine, real * sine + imag * cosine), dim=-1
            )
            .flatten(3)
            .to(x.dtype)
        )

    def frequencies(
        self, video_fhw, txt_seq_lens=None, device=None, max_txt_seq_len=None
    ):
        if max_txt_seq_len is None:
            max_txt_seq_len = (
                max(txt_seq_lens) if isinstance(txt_seq_lens, list) else txt_seq_lens
            )
        pairs = original_frequencies(
            self, video_fhw, device=torch.device("cpu"), max_txt_seq_len=max_txt_seq_len
        )
        return tuple(
            torch.view_as_real(pair).contiguous().to(device or "cpu") for pair in pairs
        )

    legacy.QwenEmbedRope.forward = frequencies
    legacy.apply_rotary_emb_qwen = rotate


def main():
    import diffusers
    from diffusers.models.transformers import transformer_qwenimage

    from tianyi.platforms.MLU_590.twinflow_runtime import load_module, sampling_loop

    legacy = load_module("base_qwen.py", "diffusers.models.transformers")
    install_rotary(legacy)
    diffusers.QwenImageTransformer2DModel = legacy.QwenImageTransformer2DModel
    diffusers.models.QwenImageTransformer2DModel = legacy.QwenImageTransformer2DModel
    transformer_qwenimage.QwenTimestepProjEmbeddings = legacy.QwenTimestepProjEmbeddings
    pipeline = load_module("pipeline_qwen.py", "diffusers.pipelines.qwenimage")
    diffusers.QwenImagePipeline = pipeline.QwenImagePipeline

    from diffusers_patch.qwen_image.modeling_qwen_image import QwenImage

    from tianyi.models.twinflow import run

    class OffloadedQwenImage(QwenImage):
        def encode_prompt(self, prompt, do_cfg=True):
            return tuple(
                embedding.to(DEVICE) if embedding is not None else None
                for embedding in super().encode_prompt(prompt, do_cfg)
            )

    @torch.no_grad()
    def load(snapshot):
        model = OffloadedQwenImage(str(snapshot), aux_time_embed=True, device="cpu")
        model.eval()
        for module in (
            model.model.text_encoder,
            model.model.transformer,
            model.model.vae,
        ):
            for parameter in module.parameters():
                parameter.data = parameter.data.clone()
        model.model.enable_model_cpu_offload(gpu_id=0, device="mlu")
        encode = model.model.encode_prompt

        def encode_with_mask(*args, **kwargs):
            embeddings, mask = encode(*args, **kwargs)
            if mask is None:
                mask = torch.ones(
                    embeddings.shape[:2], dtype=torch.long, device=embeddings.device
                )
            return embeddings, mask

        model.model.encode_prompt = encode_with_mask
        return model

    config = (
        Path(__file__).resolve().parents[3] / "models/twinflow_qwen_image/config.json"
    )
    run(load, config, __doc__, float_output=True, sampling_loop=sampling_loop)


if __name__ == "__main__":
    main()
