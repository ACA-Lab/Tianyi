"""Generate Blender instructions from a point cloud with MeshCoder on MetaX C500."""

from runpy import run_module

from transformers.integrations import deepspeed

if __name__ == "__main__":
    # DeepSpeed probes NVIDIA's compiler even for single-device inference.
    deepspeed.is_deepspeed_available = lambda: False
    run_module("tianyi.models.meshcoder.infer", run_name="__main__", alter_sys=True)
