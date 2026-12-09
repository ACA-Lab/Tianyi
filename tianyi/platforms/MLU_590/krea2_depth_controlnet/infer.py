"""Edit images with Krea 2 Depth ControlNet on MLU590."""

from tianyi.models.image_to_image import run_cli
from tianyi.models.krea2_depth_controlnet.infer import ROOT, edit, load_pipeline
from tianyi.models.modelscope_files import download_files
from tianyi.platforms.MLU_590.precision import set_precision

REVISION = "99d25c1651ad1a4c1db408249fbe393664a73e92"
CHECKPOINT_SHA256 = "78bbf8f4165eda19cea3cb06c78089221932a39e2eed8af9da741f942c47ffb3"


def configure_rope(mmdit):
    original_rope = mmdit.rope

    def rope(pos, dim, theta=1e4, ntk=1.0):
        if pos.device.type == "mlu":
            # The author builds these rotations in FP64 and returns FP32.
            return original_rope(pos.cpu(), dim, theta, ntk).to(pos.device)
        return original_rope(pos, dim, theta, ntk)

    mmdit.rope = rope


def load_mlu_pipeline(config):
    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    import_utils._peft_available = False
    set_precision()
    source = config["checkpoint"]
    filename = source["filename"]
    root = download_files(source["repo_id"], REVISION, {filename: CHECKPOINT_SHA256})
    return load_pipeline(
        config,
        device="mlu:0",
        checkpoint=root / filename,
        configure_mmdit=configure_rope,
    )


if __name__ == "__main__":
    run_cli(
        load_mlu_pipeline, edit, ROOT / "config.json", __doc__, prompt_required=False
    )
