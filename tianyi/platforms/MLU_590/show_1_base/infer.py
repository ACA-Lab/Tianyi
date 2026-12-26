"""Run the five-stage Show-1 cascade on MLU590."""

import torch
import torch_mlu  # noqa: F401
from accelerate import cpu_offload_with_hook
from torch import nn
from transformers.models.t5 import modeling_t5

from tianyi.models.show_1_sr1 import infer as show_1


class T5LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        if self.weight.dtype in (torch.float16, torch.bfloat16):
            hidden_states = hidden_states.to(self.weight.dtype)
        return self.weight * hidden_states


def enable_model_cpu_offload(pipe):
    device = torch.device("mlu:0")
    if pipe.device.type != "cpu":
        pipe.to("cpu", silence_dtype_warnings=True)
        torch.mlu.empty_cache()

    if type(pipe) is show_1.TextToVideoIFPipeline:
        pipe.unet.train()

    components = ["text_encoder", "unet"]
    if type(pipe) is show_1.VideoToVideoSDPipeline:
        components.append("vae")
    if getattr(pipe, "safety_checker", None) is not None:
        components.append("safety_checker")

    hook = None
    for name in components:
        module = getattr(pipe, name, None)
        if module is None:
            continue
        _, hook = cpu_offload_with_hook(module, device, prev_module_hook=hook)
        if name in ("text_encoder", "unet"):
            setattr(pipe, f"{name}_offload_hook", hook)
    pipe.final_offload_hook = hook


def main():
    torch.mlu.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True

    # Keep the original T5 normalization dtype when apex-mlu is installed.
    modeling_t5.T5LayerNorm = T5LayerNorm
    for pipeline in (
        show_1.TextToVideoIFPipeline,
        show_1.TextToVideoIFInterpPipeline,
        show_1.IFSuperResolutionPipeline,
        show_1.TextToVideoIFSuperResolutionPipeline_Cond,
        show_1.VideoToVideoSDPipeline,
    ):
        pipeline.enable_model_cpu_offload = enable_model_cpu_offload
    with torch.inference_mode():
        show_1.main()


if __name__ == "__main__":
    main()
