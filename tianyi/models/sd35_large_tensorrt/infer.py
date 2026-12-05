"""Generate images using NVIDIA's BF16 TensorRT pipeline for SD 3.5 Large."""

import os
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import torch
from demo_diffusion import dd_argparse, pipeline
from demo_txt2img_sd35 import parseArgs
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.text_to_image import run_cli


def prepare_models(config, root):
    graphs = Path(snapshot_download(**config["onnx"])) / "ONNX"
    weights = Path(snapshot_download(**config["framework"]))
    onnx = root / "onnx" / "StableDiffusion35Pipeline_3.5-large"
    framework = root / "framework" / "3.5-large" / "TXT2IMG"
    links = {
        **{onnx / name: graphs / name for name in ("clip_l", "clip_g", "t5", "vae")},
        onnx / "transformer": graphs / "transformer" / "bf16",
        **{
            framework / name: weights / name
            for name in (
                "tokenizer",
                "tokenizer_2",
                "tokenizer_3",
                "text_encoder",
                "text_encoder_2",
                "text_encoder_3",
                "transformer",
                "vae",
            )
        },
        framework / "flowmatcheulerdiscretescheduler" / "scheduler": weights
        / "scheduler",
    }
    for path, target in links.items():
        if not path.is_symlink():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(target, target_is_directory=True)


def load_pipeline(config, cleanup):
    root = Path("/outputs/.sd35-large-tensorrt")
    prepare_models(config, root)
    launch_directory = Path.cwd()
    os.chdir(root)
    sampling = config["sampling"]
    argv = sys.argv
    sys.argv = [
        argv[0],
        "prompt",
        "--version",
        "3.5-large",
        "--bf16",
        "--build-static-batch",
        "--low-vram",
        "--height",
        str(sampling["height"]),
        "--width",
        str(sampling["width"]),
        "--denoising-steps",
        str(sampling["num_inference_steps"]),
        "--guidance-scale",
        str(sampling["guidance_scale"]),
        "--onnx-dir",
        str(root / "onnx"),
        "--engine-dir",
        str(root / "engine"),
        "--framework-model-dir",
        str(root / "framework"),
        "--output-dir",
        str(root),
    ]
    try:
        args = parseArgs()
    finally:
        sys.argv = argv

    _, engines, _ = dd_argparse.process_pipeline_args(args)
    demo = pipeline.StableDiffusion35Pipeline.FromArgs(
        args, pipeline_type=pipeline.PIPELINE_TYPE.TXT2IMG
    )
    demo.load_engines(framework_model_dir=args.framework_model_dir, **engines)
    demo.device_memory_sizes = demo.get_device_memory_sizes()
    demo.load_resources(args.height, args.width, batch_size=1, seed=42)
    cleanup.callback(demo.teardown)
    os.chdir(launch_directory)
    return demo


@torch.inference_mode()
def generate(demo, prompt, *, seed, height, width, negative_prompt, **sampling):
    demo.seed = seed
    demo.generator.manual_seed(seed)
    images, _ = demo.infer([prompt], [negative_prompt], height, width, save_image=False)
    pixels = ((images[0] + 1) * 255 / 2).clamp(0, 255).permute(1, 2, 0).round()
    return Image.fromarray(pixels.byte().cpu().numpy())


if __name__ == "__main__":
    with ExitStack() as cleanup:
        run_cli(
            partial(load_pipeline, cleanup=cleanup),
            Path(__file__).with_name("config.json"),
            __doc__,
            generate=generate,
        )
