"""Generate an image with SDXL Turbo TensorRT and a PyTorch VAE."""

import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import models
import torch
from cuda import cudart
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, root, cleanup):
    base = snapshot_download(**config["base"])
    original_get_path = models.get_path

    def get_model_path(version, pipeline, controlnets=None):
        if version == "xl-turbo" and pipeline.is_sd_xl_base() and controlnets is None:
            return base
        return original_get_path(version, pipeline, controlnets)

    models.get_path = get_model_path
    from demo_txt2img_xl import StableDiffusionXLPipeline, parseArgs
    from utilities import process_pipeline_args

    graphs = Path(snapshot_download(**config["onnx"]))
    onnx = root / "onnx"
    onnx.mkdir()
    for name in ("clip.opt", "clip2.opt", "unetxl.opt"):
        (onnx / name).symlink_to(graphs / name, target_is_directory=True)

    sampling = config["sampling"]
    argv = sys.argv
    sys.argv = [
        argv[0],
        "prompt",
        "--version",
        "xl-turbo",
        "--width",
        str(sampling["width"]),
        "--height",
        str(sampling["height"]),
        "--denoising-steps",
        str(sampling["num_inference_steps"]),
        "--guidance-scale",
        str(sampling["guidance_scale"]),
        "--framework-model-dir",
        str(root / "framework"),
        "--output-dir",
        str(root),
        "--num-warmup-runs",
        "0",
    ]
    try:
        args = parseArgs()
    finally:
        sys.argv = argv
    init, engines, _ = process_pipeline_args(args)
    pipeline = StableDiffusionXLPipeline(**init)
    pipeline.loadEngines(
        args.framework_model_dir, str(onnx), str(root / "engine"), **engines
    )
    status, memory = cudart.cudaMalloc(pipeline.get_max_device_memory())
    if status:
        raise RuntimeError(f"TensorRT device allocation failed: {status}")
    pipeline.activateEngines(memory)
    pipeline.loadResources(args.height, args.width, args.batch_size, 42)
    cleanup.callback(pipeline.teardown)
    return pipeline.base


@torch.inference_mode()
def generate(pipe, prompt, *, seed, width, height, negative_prompt, **sampling):
    pipe.seed = seed
    pipe.generator.manual_seed(seed)
    images, _ = pipe.infer([prompt], [negative_prompt], height, width, save_image=False)
    torch.cuda.synchronize()
    pixels = ((images[0] + 1) * 127.5).clamp(0, 255).round().byte()
    return Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())


if __name__ == "__main__":
    with (
        TemporaryDirectory(prefix="sdxl-turbo-tensorrt-", dir="/outputs") as directory,
        ExitStack() as cleanup,
    ):
        run_cli(
            partial(load_pipeline, root=Path(directory), cleanup=cleanup),
            Path(__file__).with_name("config.json"),
            __doc__,
            generate=generate,
        )
