"""Enhance an RGB image with NVIDIA Harmonizer on MetaX C500."""

import io
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch.nn import functional as F

from tianyi.models.nvidia_harmonizer import infer
from tianyi.platforms.MUXI_C500._linear import token_projection


def rms_norm(x, weight, eps, sm_margin, zero_centered_gamma):
    scale = weight + 1 if zero_centered_gamma else weight
    return F.rms_norm(x, (x.size(-1),), scale, eps)


def fixed_linear(x, weight):
    if weight.dtype != torch.bfloat16 or x.dtype != torch.bfloat16:
        return F.linear(x, weight)
    values = x.reshape(-1, x.size(-1))
    if len(values) == 2304 and weight.size(1) >= 1280:
        output = token_projection(values, weight, columns=1280)
    else:
        blocks = []
        for block in values.split(256):
            padded = F.pad(block, (0, 0, 0, 256 - len(block)))
            blocks.append(F.linear(padded, weight)[: len(block)])
        output = torch.cat(blocks)
    return output.view(*x.shape[:-1], weight.size(0))


ops = torch.library.Library("tex_ts", "DEF")
ops.define(
    "rmsnorm_fwd_inf_ts(Tensor x, Tensor weight, float eps, int sm_margin, "
    "bool zero_centered_gamma) -> Tensor"
)
ops.impl("rmsnorm_fwd_inf_ts", rms_norm, "CUDA")
ops.define("fixed_linear(Tensor x, Tensor weight) -> Tensor")
ops.impl("fixed_linear", fixed_linear, "CUDA")


def load_model(config):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    path = hf_hub_download(**config["checkpoint"])
    model = torch.jit.load(path, map_location="cuda:0").eval()
    for node in model.graph.nodes():
        if (
            node.kind() == "prim::Constant"
            and "value" in node.attributeNames()
            and node.kindOf("value") == "t"
        ):
            value = node.t("value")
            # TorchScript uses these zero-dimensional constants for CPU shape arithmetic.
            if value.ndim == 0 and value.is_cuda:
                node.t_("value", value.cpu())

    packed = io.BytesIO()
    torch.jit.save(model, packed)
    del model
    torch.cuda.empty_cache()
    packed.seek(0)
    model = torch.jit.load(packed).eval()
    # The frozen graph stores its own benchmark and deterministic flags.
    graph = model.graph
    for node in list(graph.nodes()):
        if node.kind() == "aten::_convolution":
            with graph.insert_point_guard(node):
                node.replaceInput(9, graph.insertConstant(False))
                node.replaceInput(10, graph.insertConstant(True))
        elif node.kind() == "aten::linear" and node.inputsAt(2).toIValue() is None:
            linear = graph.create("tex_ts::fixed_linear", list(node.inputs())[:2])
            linear.output().setType(node.output().type())
            linear.insertBefore(node)
            node.output().replaceAllUsesWith(linear.output())
            node.destroy()
    return model


if __name__ == "__main__":
    infer.run_cli(
        load_model,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
