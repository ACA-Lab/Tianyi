import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from wan.modules.model import WanModel

from tianyi.platforms.Ascend_910B.nf4 import expand


class ExpertLinear(torch.nn.Linear):
    def forward(self, x):
        bias = self.bias.bfloat16() if self.bias is not None else None
        return torch.nn.functional.linear(x.bfloat16(), self.weight, bias).to(x.dtype)


def unpack(tensors, key):
    meta = tensors.get_tensor(key + ".quant_state.bitsandbytes__nf4")
    state = json.loads(meta.numpy().tobytes())
    indices = tensors.get_tensor(key + ".absmax").flatten()
    scales = tensors.get_tensor(key + ".nested_absmax").flatten()
    code = tensors.get_tensor(key + ".nested_quant_map")
    blocks = scales.repeat_interleave(state["nested_blocksize"])[: indices.numel()]
    absmax = code[indices.long()] * blocks + state["nested_offset"]
    return expand(
        tensors.get_tensor(key), state, absmax, tensors.get_tensor(key + ".quant_map")
    )


def load_quantized_model(model_dir, device):
    root = Path(model_dir)
    config = json.loads((root / "config.json").read_text())
    with init_empty_weights():
        model = WanModel(**{k: v for k, v in config.items() if not k.startswith("_")})
    state = {}
    with safe_open(
        root / "model.safetensors", framework="pt", device=device
    ) as tensors:
        for key, ref in model.state_dict().items():
            path, _, name = key.rpartition(".")
            layer = model.get_submodule(path)
            if isinstance(layer, torch.nn.Linear) and name == "weight":
                state[key] = unpack(tensors, key)
                model.set_submodule(
                    path,
                    ExpertLinear(
                        layer.in_features,
                        layer.out_features,
                        bias=layer.bias is not None,
                        device="meta",
                    ),
                )
            else:
                state[key] = tensors.get_tensor(key).to(ref.dtype)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False)
