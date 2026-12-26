"""Run the non-temporal Harmonizer checkpoint on MLU590."""

from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download

from tianyi.models.image_to_image import run_cli
from tianyi.models.nvidia_harmonizer import infer

DEVICE = "mlu:0"


def rmsnorm(x, weight, eps, _sm_margin, zero_centered_gamma):
    x32 = x.float()
    inverse_rms = torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + eps)
    gamma = weight.float() + 1.0 if zero_centered_gamma else weight.float()
    return (x32 * inverse_rms * gamma).to(x.dtype)


def load_model(config):
    checkpoint = hf_hub_download(**config["checkpoint"])
    model = torch.jit.load(checkpoint, map_location=DEVICE).eval()
    for node in model.graph.nodes():
        if node.kind() != "prim::Constant" or not node.hasAttribute("value"):
            continue
        kind = node.kindOf("value")
        if kind == "s" and node.s("value") in ("cuda", "cuda:0"):
            node.s_("value", DEVICE if ":" in node.s("value") else "mlu")
        elif kind == "t":
            value = node.t("value")
            # TorchScript keeps these constants in scalar CPU shape arithmetic.
            if (
                value.ndim == 0
                and value.dtype == torch.int64
                and int(value.cpu()) in (1, 2, 3, 4)
            ):
                node.t_("value", value.cpu())
    return model


def main():
    ops = torch.library.Library("tex_ts", "FRAGMENT")
    ops.define(
        "rmsnorm_fwd_inf_ts(Tensor input, Tensor weight, float eps, "
        "int sm_margin, bool zero_centered_gamma) -> Tensor"
    )
    ops.impl("rmsnorm_fwd_inf_ts", rmsnorm, "CompositeExplicitAutograd")
    run_cli(
        load_model,
        partial(infer.edit, device=DEVICE),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )


if __name__ == "__main__":
    main()
