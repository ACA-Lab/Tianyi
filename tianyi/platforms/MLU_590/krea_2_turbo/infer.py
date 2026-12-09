"""Generate images with the original Krea 2 Turbo checkpoint on MLU590."""

from pathlib import Path

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/krea_2_turbo/config.json"
REVISION = "99d25c1651ad1a4c1db408249fbe393664a73e92"
CHECKPOINT_SHA256 = "78bbf8f4165eda19cea3cb06c78089221932a39e2eed8af9da741f942c47ffb3"


def load_pipeline(config):
    import diffusers_mlu  # noqa: F401

    from tianyi.models.krea2_native import load_base

    set_precision()
    source = config["checkpoint"]
    filename = source["filename"]
    root = download_files(source["repo_id"], REVISION, {filename: CHECKPOINT_SHA256})
    pipe = load_base(config, checkpoint_path=root / filename)

    rotary = pipe.transformer.rotary_emb
    forward = rotary.forward

    def rotary_tables(ids):
        # The native rotary table uses FP64 before returning FP32 cosines and sines.
        return tuple(table.to(ids.device) for table in forward(ids.cpu()))

    rotary.forward = rotary_tables
    pipe.enable_model_cpu_offload(gpu_id=0, device="mlu")
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
