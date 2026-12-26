"""Load Krea 2 Turbo and its adapters with the native MLU runtime."""

from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.modelscope_files import download_files
from tianyi.platforms.MLU_590.precision import set_precision

REVISION = "99d25c1651ad1a4c1db408249fbe393664a73e92"
CHECKPOINT_SHA256 = "78bbf8f4165eda19cea3cb06c78089221932a39e2eed8af9da741f942c47ffb3"


def download_turbo_directory(source):
    return snapshot_download(
        "pinecoresystems/Krea-2-Turbo",
        revision="96c087e6055513f778d2242ce6dbf97d6ac5dde2",
        allow_patterns=source["allow_patterns"],
    )


def load_turbo(config):
    import diffusers_mlu  # noqa: F401

    from tianyi.models.krea2_native import load_base

    set_precision()
    source = config["checkpoint"]
    filename = source["filename"]
    root = download_files(source["repo_id"], REVISION, {filename: CHECKPOINT_SHA256})
    pipe = load_base(config, checkpoint_path=root / filename)

    keep_rotary_on_cpu(pipe.transformer)
    return pipe


def keep_rotary_on_cpu(transformer):
    rotary = transformer.rotary_emb
    forward = rotary.forward

    def rotary_tables(ids):
        # The native rotary table uses FP64 before returning FP32 cosines and sines.
        return tuple(table.to(ids.device) for table in forward(ids.cpu()))

    rotary.forward = rotary_tables


def load_pipeline(config, *, adapter_name=None):
    pipe = load_turbo(config)
    if adapter_name is not None:
        adapter = Path(hf_hub_download(**config["adapter"]))
        pipe.transformer.load_lora_adapter(
            str(adapter.parent), weight_name=adapter.name, adapter_name=adapter_name
        )
    pipe.enable_model_cpu_offload(gpu_id=0, device="mlu")
    return pipe
