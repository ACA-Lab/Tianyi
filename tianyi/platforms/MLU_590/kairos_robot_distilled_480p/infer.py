"""Generate 480p video with Kairos Robot 4B Distilled on MLU590."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

from tianyi.models.video_diffusion import read_requests

ROOT = Path("/opt/tianyi/kairos")
CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/kairos_robot_distilled_480p/config.json"
)


def register_bundled_fla():
    # Load the bundled video layers without importing FLA's language models.
    for name in ("kairos.third_party.fla", "kairos.third_party.fla.models"):
        package = ModuleType(name)
        package.__package__ = name
        package.__path__ = [str(ROOT.joinpath(*name.split(".")))]
        sys.modules[name] = package


def load_pipeline(settings):
    import torch
    from awq.modules.linear import gemm
    from huggingface_hub import hf_hub_download, snapshot_download
    from kairos.apis.builder import build_model_pipeline
    from kairos.modules.utils import parallel_state
    from mmengine import Config

    gemm.TRITON_AVAILABLE = False
    config = Config.fromfile(
        ROOT / "kairos/configs" / settings["architecture"]
    ).pipeline
    config.pretrained_dit = hf_hub_download(
        settings["repository"], settings["checkpoint"], revision=settings["revision"]
    )
    config.pipeline_args.vae_path = hf_hub_download(
        "Wan-AI/Wan2.1-T2V-14B", "Wan2.1_VAE.pth", revision=settings["vae_revision"]
    )
    config.pipeline_args.text_encoder_path = snapshot_download(
        "Qwen/Qwen2.5-VL-7B-Instruct-AWQ",
        revision=settings["awq_revision"],
        allow_patterns=["*.json", "*.safetensors", "merges.txt"],
    )
    parallel_state.reset_cfg()
    model = build_model_pipeline(config).eval()
    model.pipe.prompter.text_encoder.lm_head = torch.nn.Identity()
    return model


def main():
    requests = read_requests(__doc__)
    for package in (
        "transformer_engine",
        "awq_ext",
        "flash_attn_interface",
        "deepspeed",
    ):
        sys.modules[package] = None

    import torch
    import torch.distributed as dist
    from flash_attn import __mlu_version__  # noqa: F401

    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    torch.backends.cudnn.allow_tf32 = True
    torch.mlu.set_device(0)

    register_bundled_fla()
    # Register the DMD pipeline and the Transformers activation alias before AutoAWQ.
    from kairos.apis import kairos_embodied_api  # noqa: F401
    from kairos.modules.utils import save_video
    from kairos.pipelines import kairos_embodied_pipeline_dmd  # noqa: F401

    settings = json.loads(CONFIG.read_text())
    example = json.loads((ROOT / "examples/example_t2v_480P.json").read_text())
    with TemporaryDirectory(prefix="kairos-") as temp:
        rendezvous = (Path(temp) / "cncl").as_uri()
        dist.init_process_group("cncl", init_method=rendezvous, rank=0, world_size=1)
        try:
            model = load_pipeline(settings)
            for request in requests:
                frames = model(
                    prompt=request["prompt"],
                    negative_prompt=example["negative_prompt"],
                    seed=request["seed"],
                    rand_device="cpu",
                    width=640,
                    height=480,
                    num_frames=81,
                    cfg_scale=5,
                    tiled=True,
                    tile_size=(30, 52),
                    tile_stride=(15, 26),
                )
                output = Path(request["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                save_video(frames, str(output), fps=16, quality=5)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
