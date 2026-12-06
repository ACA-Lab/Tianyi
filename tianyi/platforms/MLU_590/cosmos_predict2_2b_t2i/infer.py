"""Generate images with Cosmos Predict2 2B on MLU590."""

from types import MethodType

import torch
import torch_mlu  # noqa: F401
from transformers.models.t5.modeling_t5 import T5LayerNorm

from tianyi.models.cosmos_predict2_2b_t2i.infer import build_pipeline, main


def t5_layer_norm(self, hidden_states):
    variance = hidden_states.float().pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
    if self.weight.dtype in (torch.float16, torch.bfloat16):
        hidden_states = hidden_states.to(self.weight.dtype)
    return self.weight * hidden_states


def load_pipeline(config):
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True

    pipe = build_pipeline(config)
    # Use FP32 variance accumulation when Transformers selects the vendor Apex norm.
    for module in pipe.text_encoder.modules():
        if isinstance(module, T5LayerNorm) and not hasattr(module, "variance_epsilon"):
            module.variance_epsilon = module.eps
            module.forward = MethodType(t5_layer_norm, module)
    pipe.enable_model_cpu_offload(device="mlu:0")
    return pipe


if __name__ == "__main__":
    main(load=load_pipeline)
