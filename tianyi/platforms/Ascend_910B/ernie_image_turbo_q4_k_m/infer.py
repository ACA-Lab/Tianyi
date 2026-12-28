"""Run ERNIE-Image Turbo with its prompt enhancer and Q4_K_M denoiser."""

import torch

from tianyi.platforms.Ascend_910B.comfy_klein import main


def setup(work, config, graph):
    import nodes
    from comfy_extras.nodes_primitive import StringMultiline
    from comfy_extras.nodes_string import StringReplace
    from comfy_extras.nodes_textgen import TextGenerate
    from gguf_nodes.nodes import UnetLoaderGGUF
    from gguf_nodes.ops import GGMLOps

    torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})

    class ResidentLinear(GGMLOps.Linear):
        # Reuse the decoded matrix across Euler steps while it stays on the NPU.
        decoded = None

        def _apply(self, *args, **kwargs):
            self.decoded = None
            return super()._apply(*args, **kwargs)

        def get_weight(self, tensor, dtype):
            if tensor is None or tensor is not self.weight:
                return super().get_weight(tensor, dtype)
            kind = getattr(tensor, "tensor_type", None)
            if (
                kind is None
                or kind.name not in {"Q4_K", "Q5_K", "Q6_K"}
                or tensor.device.type != "npu"
                or tensor.is_inference()
                or getattr(tensor, "patches", None)
                or self.training
                or torch.is_grad_enabled()
            ):
                self.decoded = None
                return super().get_weight(tensor, dtype)

            if self.decoded is not None:
                source, version, weight = self.decoded
                if (
                    source is tensor
                    and version == tensor._version
                    and weight.dtype == dtype
                ):
                    return weight
            weight = super().get_weight(tensor, dtype)
            self.decoded = tensor, tensor._version, weight
            return weight

    GGMLOps.Linear = ResidentLinear

    # TextGenerate receives a nested sampling mode when run outside the server.
    inputs = graph["14"]["inputs"]
    inputs["sampling_mode"] = {
        key.split(".", 1)[-1]: inputs.pop(key)
        for key in list(inputs)
        if key == "sampling_mode" or key.startswith("sampling_mode.")
    }

    def track_versions(fn):
        return torch.inference_mode(False)(torch.no_grad()(fn))

    return {
        "PrimitiveStringMultiline": StringMultiline.execute,
        "StringReplace": StringReplace.execute,
        "TextGenerate": TextGenerate.execute,
        "UnetLoaderGGUF": track_versions(UnetLoaderGGUF().load_unet),
        "KSampler": track_versions(nodes.KSampler().sample),
    }


if __name__ == "__main__":
    main(
        "ernie_image_turbo_q4_k_m",
        prompt_node="4",
        prompt_key="value",
        seed_node="7",
        seed_field="seed",
        setup=setup,
    )
