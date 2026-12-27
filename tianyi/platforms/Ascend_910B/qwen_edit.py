"""Edit images with Qwen Image Edit on Ascend 910B."""

import json
from collections import deque
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
from diffusers import (
    FlowMatchEulerDiscreteScheduler,
    QwenImageEditPipeline,
    QwenImageEditPlusPipeline,
)
from diffusers.models.normalization import RMSNorm
from diffusers.models.transformers import transformer_qwenimage as qwen
from diffusers.pipelines.qwenimage import (
    pipeline_qwenimage_edit,
    pipeline_qwenimage_edit_plus,
)

from tianyi.models.image_to_image import read_requests, run_cli
from tianyi.models.qwen_edit_lora import (
    EDIT,
    EDIT_2509,
    LIGHTNING,
    _load_adapter,
    _load_base,
    edit_contained,
)
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_noise, start_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


def edit_noise(*, original=False):
    pipeline = pipeline_qwenimage_edit if original else pipeline_qwenimage_edit_plus
    return qwen_noise(pipeline)


@contextmanager
def qwen_noise(pipeline):
    """Draw Qwen latents with the PyTorch 2.6 CPU generator."""

    def draw(shape, generator, device, dtype):
        return cpu_noise(worker, generator, shape, dtype).to(device)

    with (
        start_generator() as worker,
        patch.object(pipeline, "randn_tensor", draw),
    ):
        yield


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

    def frequencies(self, video_fhw, *args, device, **kwargs):
        # Newer Diffusers versions pass a maximum length instead of a length list.
        if kwargs.get("max_txt_seq_len") is not None:
            kwargs["max_txt_seq_len"] = int(kwargs["max_txt_seq_len"])
        tables = forward(self, video_fhw, *args, device=torch.device("cpu"), **kwargs)
        return tuple(torch.view_as_real(f).contiguous().to(device) for f in tables)

    qwen.QwenEmbedRope.forward = frequencies
    qwen.apply_rotary_emb_qwen = rotate
    try:
        yield
    finally:
        qwen.QwenEmbedRope.forward = forward
        qwen.apply_rotary_emb_qwen = apply_rotary


class ConditioningReady(Exception):
    """The pipeline has encoded both prompts and is about to sample noise."""


class StagedConditioning:
    @property
    def _execution_device(self):
        return torch.device("npu:0")

    def encode_prompt(self, **kwargs):
        if self.encoding:
            result = super().encode_prompt(**kwargs)
            self.embeddings.append(
                tuple(x.cpu() if x is not None else None for x in result)
            )
            return result
        return tuple(
            x.to(self._execution_device) if x is not None else None
            for x in self.embeddings.popleft()
        )

    def prepare_latents(self, *args, **kwargs):
        if self.encoding:
            raise ConditioningReady
        return super().prepare_latents(*args, **kwargs)

    @torch.inference_mode()
    def edit_batch(self, requests, edit, sampling):
        # Run the same preprocessing twice so each pass needs only one model in memory.
        self.text_encoder.to(self._execution_device)
        self.encoding = True
        cache = []
        for request in requests:
            self.embeddings = deque()
            try:
                edit(self, request, sampling)
            except ConditioningReady:
                cache.append(self.embeddings)
            else:
                raise RuntimeError("Expected Qwen to prepare latents after encoding")

        self.text_encoder.cpu()
        torch.npu.empty_cache()
        self.vae.to(self._execution_device)
        if getattr(self, "controlnet", None) is not None:
            self.controlnet.to(self._execution_device)
        self.transformer.to(self._execution_device)
        self.encoding = False
        for request, embeddings in zip(requests, cache, strict=True):
            self.embeddings = embeddings
            edit(self, request, sampling)
            if embeddings:
                raise RuntimeError("Unused Qwen prompt embeddings")


class StagedEditPipeline(StagedConditioning, QwenImageEditPlusPipeline):
    pass


class StagedOriginalPipeline(StagedConditioning, QwenImageEditPipeline):
    pass


def rms_norm(layer, hidden_states):
    # Preserve the eager BF16 rounding point before the learned scale.
    variance = hidden_states.float().square().mean(-1, keepdim=True)
    output = hidden_states * torch.rsqrt(variance + layer.eps)
    if layer.weight is None:
        return output.to(hidden_states.dtype)
    if layer.weight.dtype in (torch.float16, torch.bfloat16):
        output = output.to(layer.weight.dtype)
    output = output * layer.weight
    return output if layer.bias is None else output + layer.bias


def run_staged(name, loader, edit, *, image_count=None, eager_rms=True, requests=None):
    use_fp32()
    path = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    if requests is None:
        requests = read_requests(__doc__, image_count=image_count)
    config = json.loads(path.read_text())
    with real_rope():
        pipe = loader(config)
        if eager_rms:
            for module in (
                pipe.vae,
                pipe.transformer,
                getattr(pipe, "controlnet", None),
            ):
                if module is None:
                    continue
                for layer in module.modules():
                    if isinstance(layer, RMSNorm):
                        layer.forward = MethodType(rms_norm, layer)
        pipe.edit_batch(requests, edit, config["sampling"])


def run_checkpoint(name, edit, *, original=False):
    pipeline = StagedOriginalPipeline if original else StagedEditPipeline

    def load_pipeline(config):
        torch.set_num_threads(4)
        return pipeline.from_pretrained(
            config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
        )

    # Diffusers 0.36 calls apply_rotary_emb_qwen directly.
    rope = nullcontext()
    if hasattr(qwen, "ROPE_PER_DEVICE"):
        rope = patch.dict(qwen.ROPE_PER_DEVICE, npu=partial(rotate, use_real=False))
    with edit_noise(original=original), rope:
        run_staged(name, load_pipeline, edit)


def main(
    name,
    edit=edit_contained,
    *,
    lightning=False,
    staged=False,
    eager_rms=False,
    base=EDIT_2509,
    adapter_name=None,
    image_count=None,
):
    def load_pipeline(config):
        pipeline = StagedEditPipeline if staged else QwenImageEditPlusPipeline
        if base == EDIT:
            pipeline = StagedOriginalPipeline if staged else QwenImageEditPipeline
        pipe = _load_base(pipeline, base)
        if "scheduler" in config:
            pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
                config["scheduler"]
            )
        adapter = config.get("adapter_name", adapter_name)
        _load_adapter(pipe, config["lora"], adapter)
        names = [adapter]
        weights = [config.get("adapter_weight", 1.0)]
        if lightning:
            _load_adapter(pipe, LIGHTNING, "lightning_v11")
            names.append("lightning_v11")
            weights.append(1.0)
        if lightning or "adapter_weight" in config or adapter_name:
            pipe.set_adapters(names, adapter_weights=weights)
        if not staged:
            pipe.enable_model_cpu_offload(device="npu:0")
        return pipe

    if staged:
        run_staged(
            name, load_pipeline, edit, image_count=image_count, eager_rms=eager_rms
        )
    else:
        use_fp32()
        config_path = (
            Path(__file__).resolve().parents[2] / "models" / name / "config.json"
        )
        with real_rope():
            run_cli(load_pipeline, edit, config_path, __doc__, image_count=image_count)
