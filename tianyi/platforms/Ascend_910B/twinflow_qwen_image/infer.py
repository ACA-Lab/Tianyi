"""Generate images with TwinFlow Qwen-Image on Ascend 910B."""

from types import MethodType

from diffusers.models.normalization import RMSNorm

from tianyi.models.twinflow_qwen_image.infer import OffloadedQwenImage
from tianyi.platforms.Ascend_910B.qwen_edit import real_rope, rms_norm
from tianyi.platforms.Ascend_910B.twinflow import run


def load_model(snapshot):
    model = OffloadedQwenImage(str(snapshot), aux_time_embed=True, device="cpu")
    model.prompt_device = "npu:0"
    for component in (model.model.transformer, model.model.vae):
        for layer in component.modules():
            if isinstance(layer, RMSNorm):
                layer.forward = MethodType(rms_norm, layer)
    model.model.enable_model_cpu_offload(device="npu:0")
    return model


if __name__ == "__main__":
    with real_rope():
        run("twinflow_qwen_image", load_model, __doc__, float_output=True)
