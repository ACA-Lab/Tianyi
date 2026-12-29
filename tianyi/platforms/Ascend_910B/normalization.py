import torch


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
