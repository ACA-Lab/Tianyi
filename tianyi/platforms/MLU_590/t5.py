"""Keep mixed-precision T5 projections compatible with MLU590."""

from transformers.models.t5.modeling_t5 import T5LayerNorm


def _norm_output(module, _inputs, output):
    # The FP32 T5 residual must return to FP16 before the next MLU projection.
    return output.to(module.weight.dtype)


def use_weight_dtype_for_norms(text_encoder):
    for module in text_encoder.modules():
        if isinstance(module, T5LayerNorm):
            module.register_forward_hook(_norm_output)
