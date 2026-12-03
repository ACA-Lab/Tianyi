"""Generate with the published SDXL TensorRT ONNX graphs."""

import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import demo_txt2img_xl as demo
import models
import torch
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, root):
    models.sdxl_base_path = str(download_files(**config["base"]))
    onnx_source = Path(snapshot_download(**config["onnx"])) / "sdxl-1.0-base"
    onnx = root / "onnx"
    onnx.mkdir()
    for name in ("clip", "clip2", "unetxl"):
        component = f"{name}.opt"
        (onnx / component).symlink_to(onnx_source / component, target_is_directory=True)

    args = [
        "SDXL TensorRT",
        "prompt",
        "--version",
        "xl-1.0",
        "--build-static-batch",
        "--use-cuda-graph",
        "--num-warmup-runs",
        "1",
        "--onnx-dir",
        str(onnx),
        "--engine-dir",
        str(root / "engines"),
        "--framework-model-dir",
        str(root / "models"),
        "--output-dir",
        str(root / "demo-output"),
    ]
    for key, value in config["sampling"].items():
        flag = (
            "--denoising-steps"
            if key == "num_inference_steps"
            else "--" + key.replace("_", "-")
        )
        args.extend([flag, str(value)])
    prior = sys.argv
    try:
        sys.argv = args
        demo.args = demo.parseArgs()
    finally:
        sys.argv = prior
    init, engines, run = demo.process_pipeline_args(demo.args)
    pipeline = demo.StableDiffusionXLPipeline(
        vae_scaling_factor=0.13025, enable_refiner=False, **init
    )
    pipeline.loadEngines(
        str(root / "models"), str(onnx), str(root / "engines"), **engines
    )
    status, memory = demo.cudart.cudaMalloc(pipeline.get_max_device_memory())
    if status:
        raise RuntimeError(f"TensorRT device allocation failed: {status}")
    pipeline.activateEngines(memory)
    pipeline.loadResources(demo.args.height, demo.args.width, demo.args.batch_size, 42)
    return pipeline, run[1:]


@torch.inference_mode()
def generate(runtime, prompt, *, seed, **sampling):
    pipeline, run = runtime
    pipeline.base.seed = seed
    image = pipeline.run([prompt], *run)[0]
    pixels = ((image + 1) * 255 / 2).clamp(0, 255)
    return Image.fromarray(
        pixels[0].permute(1, 2, 0).round().to(torch.uint8).cpu().numpy()
    )


if __name__ == "__main__":
    with TemporaryDirectory(prefix="sdxl-tensorrt-", dir="/outputs") as directory:
        run_cli(
            partial(load_pipeline, root=Path(directory)),
            Path(__file__).with_name("config.json"),
            __doc__,
            generate=generate,
        )
