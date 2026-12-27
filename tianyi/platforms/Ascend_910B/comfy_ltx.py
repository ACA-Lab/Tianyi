"""Generate an LTX video with the model's ComfyUI workflow."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from tianyi.models.comfy_video import (
    download_weight,
    image_requests,
    prepare_reference_audio,
    prepare_workspace,
    text_requests,
)
from tianyi.platforms.Ascend_910B.comfy_klein import configure_nodes, render_frames
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


def ancestral_sampler(x, seed):
    counter = 0
    block = 4 * 108 * 2048

    def draw(sigma, sigma_next):
        nonlocal counter
        noise = torch.empty(x.numel(), dtype=torch.float32, device="cpu")
        for part in noise.split(block):
            values = normal_block(seed, part.shape, counter, fused_angle=True)
            part.copy_(torch.from_numpy(values))
            counter += 1
        return noise.reshape(x.shape).to(x)

    return draw


def video_nodes(work, config, *, native_noise=False):
    lookup = configure_nodes(work, config)
    import comfy.float
    import comfy.k_diffusion.sampling as sampling
    from comfy_extras import nodes_lt, nodes_lt_audio, nodes_video
    from ltx_video import tiled_vae_decode
    from ltx_video.quantization import stochastic_rounding_fp8

    from tianyi.models.ltx19_nodes.distill import CompleteLTX19BDistill

    default_sampler = sampling.default_noise_sampler

    def sampler(x, seed=None):
        if x.device.type == "npu" and seed is not None:
            return ancestral_sampler(x, seed)
        return default_sampler(x, seed=seed)

    if not native_noise:
        sampling.default_noise_sampler = sampler
    native = comfy.float._ck_stochastic_rounding_fp8

    def rounded(value, rng, dtype):
        if value.device.type == "npu":
            return stochastic_rounding_fp8(value, rng, dtype)
        return native(value, rng, dtype)

    comfy.float._ck_stochastic_rounding_fp8 = rounded

    def resolve(name):
        if name in {"MergeGreenGuide", "TianyiImageBatch"}:
            from tianyi.models.comfy_nodes.image_batch import ImageBatch

            return ImageBatch
        if name == "LTXIdentityOverlapConditioning":
            from BFSIdentityOverlap.ltx_identity_overlap import (
                LTXIdentityOverlapConditioning,
            )

            return LTXIdentityOverlapConditioning
        if name == "LockedVideoFixture":
            from tianyi.models.ltx23_3dreal.comfy_nodes.video_fixture import (
                LockedVideoFixture,
            )

            return LockedVideoFixture
        if name in {
            "LockedRestorationFixture",
            "CompleteActualLoraLoader",
            "ProfileOfficialGpuTiledDecode",
        }:
            from tianyi.models.ltx23_deblur.comfy_nodes import deblur

            return deblur.NODE_CLASS_MAPPINGS[name]
        if name in {
            "LTXICLoRALoaderModelOnly",
            "LTXAddVideoICLoRAGuide",
            "LTXVSetAudioRefTokens",
        }:
            from ltx_video import iclora

            return getattr(iclora, name)
        if name.startswith("Primitive"):
            from comfy_extras import nodes_primitive

            return getattr(nodes_primitive, name.removeprefix("Primitive"))
        if name == "LTXVLatentUpsampler":
            from comfy_extras.nodes_lt_upsampler import LTXVLatentUpsampler

            return LTXVLatentUpsampler
        if name == "LatentUpscaleModelLoader":
            from comfy_extras.nodes_hunyuan import LatentUpscaleModelLoader

            return LatentUpscaleModelLoader
        if name in {"LoadAudio", "VAEEncodeAudio"}:
            from comfy_extras import nodes_audio

            return getattr(nodes_audio, name)
        if name == "SolidMask":
            from comfy_extras.nodes_mask import SolidMask

            return SolidMask
        if name == "CompleteLTX19BDistill":
            return CompleteLTX19BDistill
        if name == "OTUNetLoaderW8A8":
            from int8fast.int8_unet_loader import UNetLoaderINTW8A8

            return UNetLoaderINTW8A8
        if name == "LTXVImgToVideoConditionOnly":
            from ltx_video.latents import LTXVImgToVideoConditionOnly

            return LTXVImgToVideoConditionOnly
        if name in {"LTXVTiledVAEDecode", "LTXVSpatioTemporalTiledVAEDecode"}:
            return getattr(tiled_vae_decode, name)
        for module in (nodes_lt, nodes_lt_audio, nodes_video):
            if hasattr(module, name):
                return getattr(module, name)
        return lookup(name)

    return resolve


def restoration_decode(samples, vae):
    from comfy import model_management
    from nodes import VAEDecodeTiled

    model_management.unload_all_models()
    model_management.soft_empty_cache()
    return VAEDecodeTiled().decode(
        vae, samples, tile_size=256, overlap=64, temporal_size=128, temporal_overlap=8
    )


def math_expression(expression, **inputs):
    from comfy_extras.nodes_math import MathExpressionNode

    values = {key.removeprefix("values."): value for key, value in inputs.items()}
    return MathExpressionNode.execute(expression=expression, values=values)


def resize_image(**inputs):
    from comfy_extras.nodes_post_processing import ResizeImageMaskNode

    options = {"resize_type": inputs.pop("resize_type")}
    for key in list(inputs):
        if key.startswith("resize_type."):
            options[key.split(".")[1]] = inputs.pop(key)
    return ResizeImageMaskNode.execute(resize_type=options, **inputs)


def main(
    name,
    *,
    requests=None,
    prepare_input=None,
    load_workflow=None,
    resolve=download_weight,
    prepare_adapter=None,
    image_node=None,
    prepare_image=None,
    prepare_video=None,
    video_node=None,
    video_key="file",
    prompt_node="5",
    format_prompt=str,
    copy_input=False,
    prompt_key="text",
    seed_nodes=("12",),
    save_node="21",
    handlers=None,
    encode=None,
    output_field="video",
    native_noise=False,
):
    if requests is None:
        requests = image_requests(__doc__) if image_node else text_requests(__doc__)
    root = Path(__file__).resolve().parents[2] / "models" / name
    config = json.loads((root / "config.json").read_text())
    if load_workflow:
        config, graph = load_workflow(config)
    else:
        graph = json.loads((root / "workflow.json").read_text())
    use_fp32()
    with TemporaryDirectory() as directory, cpu_generator():
        work = Path(directory)
        prepare_workspace(work, config["models"], resolve)
        if prepare_adapter:
            prepare_adapter(work, config)
        prepare_reference_audio(work, config)
        lookup = video_nodes(work, config, native_noise=native_noise)
        from comfy_api.latest import Types

        models = {}
        if video_node:
            default_prompt = graph[prompt_node]["inputs"][prompt_key]
        for index, request in enumerate(requests):
            if video_node:
                prompt = request.get("prompt") or default_prompt
            else:
                prompt = config.get("prompt_prefix", "") + format_prompt(
                    request["prompt"]
                )
            graph[prompt_node]["inputs"][prompt_key] = prompt
            for node in seed_nodes:
                graph[node]["inputs"]["noise_seed"] = request["seed"] + config.get(
                    "seed_offsets", {}
                ).get(node, 0)
            if image_node:
                source = Path(request["image"])
                path = work / "input" / f"input-{index:03d}.png"
                if prepare_video:
                    path = path.with_suffix(".mp4")
                    prepare_video(source, path)
                elif copy_input:
                    path = path.with_suffix(source.suffix)
                    shutil.copyfile(source, path)
                else:
                    with Image.open(source) as image:
                        rgb = image.convert("RGB")
                        if prepare_image:
                            rgb = prepare_image(rgb, request)
                        rgb.save(path)
                graph[image_node]["inputs"]["file" if prepare_video else "image"] = (
                    path.name
                )
            if video_node:
                filename = f"input-{index:03d}.mp4"
                shutil.copyfile(request["video"], work / "input" / filename)
                graph[video_node]["inputs"][video_key] = filename
            if prepare_input:
                prepare_input(work / "input", graph, request)
            video = render_frames(
                graph,
                lookup,
                models,
                save_node=save_node,
                output_field=output_field,
                handlers={
                    "ResizeImageMaskNode": resize_image,
                    "ComfyMathExpression": math_expression,
                    "LTXRestorationGPUDecode": restoration_decode,
                    **(handlers or {}),
                },
            )
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            if encode:
                encode(video, output, graph[save_node]["inputs"]["frame_rate"])
            else:
                video.save_to(
                    str(output),
                    format=Types.VideoContainer("mp4"),
                    codec=Types.VideoCodec("auto"),
                    metadata=None,
                    crf=None,
                )
            torch.npu.synchronize()


def run_zoom_workflow(name):
    import imageio_ffmpeg

    from tianyi.models.ltx_zoom_control import write_zoom_control

    def prepare_video(source, target):
        write_zoom_control(source, target, ffmpeg=(imageio_ffmpeg.get_ffmpeg_exe(),))

    main(
        name,
        image_node="8",
        seed_nodes=("16",),
        save_node="26",
        prepare_video=prepare_video,
    )
