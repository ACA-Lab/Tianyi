"""Edit images with Qwen Image Edit 2509 on Ascend 910B."""

from contextlib import contextmanager
from pathlib import Path

import torch
from diffusers import QwenImageEditPlusPipeline
from diffusers.models.transformers import transformer_qwenimage as qwen

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import (
    EDIT_2509,
    LIGHTNING,
    _load_adapter,
    _load_base,
    edit_contained,
)
from tianyi.platforms.Ascend_910B.device import use_fp32


def rotate(x, freqs_cis, use_real=True, use_real_unbind_dim=-1):
    if use_real:
        return apply_rotary(x, freqs_cis, use_real, use_real_unbind_dim)
    real, imag = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
    cos, sin = freqs_cis.unsqueeze(1).unbind(-1)
    pair = real * cos - imag * sin, real * sin + imag * cos
    return torch.stack(pair, dim=-1).flatten(3).to(x.dtype)


apply_rotary = qwen.apply_rotary_emb_qwen


@contextmanager
def real_rope():
    # Keep complex frequency tables on CPU. Only real pairs cross to the NPU.
    forward = qwen.QwenEmbedRope.forward

    def frequencies(self, video_fhw, txt_seq_lens, device):
        tables = forward(self, video_fhw, txt_seq_lens, torch.device("cpu"))
        return tuple(torch.view_as_real(f).contiguous().to(device) for f in tables)

    qwen.QwenEmbedRope.forward = frequencies
    qwen.apply_rotary_emb_qwen = rotate
    try:
        yield
    finally:
        qwen.QwenEmbedRope.forward = forward
        qwen.apply_rotary_emb_qwen = apply_rotary


def main(name, edit=edit_contained, *, lightning=False):
    use_fp32()
    config_path = Path(__file__).resolve().parents[2] / "models" / name / "config.json"

    def load_pipeline(config):
        pipe = _load_base(QwenImageEditPlusPipeline, EDIT_2509)
        adapter = config["adapter_name"]
        _load_adapter(pipe, config["lora"], adapter)
        names = [adapter]
        weights = [config.get("adapter_weight", 1.0)]
        if lightning:
            _load_adapter(pipe, LIGHTNING, "lightning_v11")
            names.append("lightning_v11")
            weights.append(1.0)
        pipe.set_adapters(names, adapter_weights=weights)
        pipe.enable_model_cpu_offload(device="npu:0")
        return pipe

    with real_rope():
        run_cli(load_pipeline, edit, config_path, __doc__)
