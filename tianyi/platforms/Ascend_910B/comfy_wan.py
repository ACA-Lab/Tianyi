"""Run Wan workflows on Ascend."""

import json
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import imageio_ffmpeg
import torch

from tianyi.models.comfy_video import download_weight, encode_ffv1, prepare_workspace
from tianyi.models.ltxv_webp import encode_webp
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.comfy_klein import execute_graph, render_frames
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sampler_noise


def cpu_solver(sample):
    def solve(model, noise, sigmas, **kwargs):
        device = noise.device

        def denoise(x, sigma, **options):
            return model(x.to(device), sigma.to(device), **options).cpu()

        return sample(denoise, noise.cpu(), sigmas.cpu(), **kwargs).to(device)

    return solve


def scalar_expm1(value):
    if value.numel() == 1 and value.dtype == torch.float32:
        return torch.expm1(value.cpu()).to(value.device)
    return torch.expm1(value)


class UniPCTorch:
    """Evaluate the small scalar expm1 on CPU to avoid cancellation on NPU."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def expm1(value):
        return torch.expm1(value.cpu()).to(value.device)


def unpack_weights(state):
    from gguf_nodes.dequant import dequantize_tensor, is_quantized

    for key, weight in state.items():
        if is_quantized(weight):
            state[key] = dequantize_tensor(weight).as_subclass(torch.Tensor)
    return state


def gguf_clip_loader():
    from gguf_nodes.nodes import CLIPLoaderGGUF

    class TextEncoder(CLIPLoaderGGUF):
        def load_data(self, ckpt_paths):
            return [unpack_weights(state) for state in super().load_data(ckpt_paths)]

    return TextEncoder()


def load_text_encoder(node):
    import nodes

    if node["class_type"] == "CLIPLoader":
        return nodes.CLIPLoader().load_clip(**node["inputs"])

    return gguf_clip_loader().load_clip(**node["inputs"])


def scalar_shifts():
    from gguf_nodes import dequant

    def shift(blocks, shifts):
        # Q3_K, Q4_K and Q6_K unpack each byte along the penultimate axis.
        bits = 8 // shifts.numel()
        return torch.cat([blocks >> k for k in range(0, 8, bits)], dim=-2)

    return patch.object(dequant, "right_shift", shift)


def load_transformer(inputs, *, quantized=False):
    from gguf_nodes import nodes

    if quantized:
        return nodes.UnetLoaderGGUF().load_unet(**inputs)

    load = nodes.gguf_sd_loader

    def unpack(*args, **kwargs):
        state, extra = load(*args, **kwargs)
        return unpack_weights(state), extra

    with patch.object(nodes, "gguf_sd_loader", unpack):
        return nodes.UnetLoaderGGUF().load_unet(**inputs)


@contextmanager
def wan_workspace(
    config,
    sampler=None,
    *,
    npu_solver=False,
    resolve=download_weight,
    disable_hf32=True,
    cpu_rope=True,
):
    if disable_hf32:
        use_fp32()
    else:
        torch.npu.set_device(0)
    with patch.object(sys, "argv", [sys.argv[0], *config["server_args"]]):
        import comfy.options

        comfy.options.enable_args_parsing()
        import nodes

    import comfy.model_management as mm
    import folder_paths
    from comfy.extra_samplers import uni_pc

    if sampler == "lcm":
        from comfy.k_diffusion import sampling

        solver = patch.object(sampling, "default_noise_sampler", sampler_noise)
    elif sampler == "dpmpp_sde":
        # DPM++ SDE calls the tensor method for both scalar steps.
        solver = patch.object(torch.Tensor, "expm1", scalar_expm1)
    elif sampler in (None, "euler"):
        solver = nullcontext()
    elif npu_solver:
        solver = patch.object(uni_pc, "torch", UniPCTorch())
    else:
        solver = patch.object(uni_pc, "sample_unipc", cpu_solver(uni_pc.sample_unipc))
    with (
        TemporaryDirectory() as directory,
        patch.object(mm, "supports_fp64", return_value=False, create=True)
        if cpu_rope
        else nullcontext(),
        solver,
    ):
        work = Path(directory)
        prepare_workspace(work, config["models"], resolve=resolve)
        folder_paths.set_input_directory(str(work / "input"))
        folder_paths.set_output_directory(str(work / "output"))
        for folder in (work / "models").iterdir():
            folder_paths.add_model_folder_path(
                folder.name, str(folder), is_default=True
            )
        yield work, nodes


def lookup(kind):
    import nodes
    from comfy_extras import nodes_hunyuan, nodes_model_advanced, nodes_video, nodes_wan

    if kind == "UnetLoaderGGUF":
        from gguf_nodes.nodes import UnetLoaderGGUF

        return UnetLoaderGGUF
    if kind == "ModelSamplingSD3":
        return nodes_model_advanced.ModelSamplingSD3
    if kind == "EmptyHunyuanLatentVideo":
        return nodes_hunyuan.EmptyHunyuanLatentVideo
    if kind in {"BasicScheduler", "KSamplerSelect", "SamplerCustom"}:
        from comfy_extras import nodes_custom_sampler

        return getattr(nodes_custom_sampler, kind)
    if kind == "CreateVideo":
        return nodes_video.CreateVideo
    return (
        getattr(nodes_wan, kind) if hasattr(nodes_wan, kind) else getattr(nodes, kind)
    )


def render_video(graph, models, output, target, *, cache_keys=(), handlers=None):
    from comfy_extras import nodes_video

    settings = graph[output]["inputs"]
    # The caller selects no_grad when decoded weights need version counters.
    video = execute_graph(
        graph,
        lookup,
        models,
        save_node=output,
        output_field="video",
        cache_keys=cache_keys,
        handlers=handlers,
    )
    video.save_to(
        str(target),
        format=nodes_video.Types.VideoContainer(settings["format"]),
        codec=nodes_video.Types.VideoCodec("auto"),
        metadata=None,
        crf=None,
    )


def save_animation(frames, settings, directory, save, target):
    from comfy_api.latest import _ui as ui

    ui.ImageSaveHelper.save_animated_webp(
        frames,
        settings["filename_prefix"],
        ui.FolderType.output,
        None,
        settings["fps"],
        settings["lossless"],
        settings["quality"],
        4,
    )
    (webp,) = directory.glob("*.webp")
    save(webp, target, settings["fps"])
    webp.unlink(missing_ok=True)


@torch.inference_mode()
def generate(
    name,
    requests,
    condition=None,
    save=None,
    *,
    prompt,
    negative,
    shift,
    sampler,
    output,
    npu_solver=False,
    quantized=False,
):
    root = Path(__file__).resolve().parents[2] / "models" / name
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    with (
        wan_workspace(
            config, graph[sampler]["inputs"]["sampler_name"], npu_solver=npu_solver
        ) as (work, nodes),
        scalar_shifts() if quantized else nullcontext(),
    ):
        from comfy_extras.nodes_model_advanced import ModelSamplingSD3

        clip = load_text_encoder(graph["2"])
        if graph["1"]["class_type"] == "UNETLoader":
            model = nodes.UNETLoader().load_unet(**graph["1"]["inputs"])
        else:
            model = load_transformer(graph["1"]["inputs"], quantized=quantized)
        if graph["3"]["class_type"] == "WanPrefixedVAELoader":
            from tianyi.models.calcuis_wan21_t2v_q4_k_m.custom_nodes.wan_vae import (
                WanPrefixedVAELoader,
            )

            vae = WanPrefixedVAELoader().load(**graph["3"]["inputs"])
        else:
            vae = nodes.VAELoader().load_vae(**graph["3"]["inputs"])
        models = {
            "2": clip,
            "3": vae,
            shift: ModelSamplingSD3().patch(model[0], graph[shift]["inputs"]["shift"]),
            negative: nodes.CLIPTextEncode().encode(
                clip[0], graph[negative]["inputs"]["text"]
            ),
        }
        settings = graph[output]["inputs"]
        for row in requests:
            graph[prompt]["inputs"]["text"] = row["prompt"]
            graph[sampler]["inputs"]["seed"] = row["seed"]
            target = Path(row["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            if condition:
                condition(row, graph, models)
            if graph[output]["class_type"] == "SaveVideo":
                render_video(graph, models, output, target)
                continue
            frames = render_frames(graph, lookup, models, save_node=output)
            save_animation(frames, settings, work / "output", save, target)


def rgb_image(row, graph, models, *, node="4"):
    import folder_paths
    from PIL import Image

    path = Path(folder_paths.get_input_directory()) / graph[node]["inputs"]["image"]
    with Image.open(row["image"]) as image:
        image.convert("RGB").save(path)


def start_image(row, graph, models, *, node="4"):
    import folder_paths

    image = Path(row["image"]).resolve()
    folder_paths.set_input_directory(str(image.parent))
    graph[node]["inputs"]["image"] = image.name


def save_video(webp, target, fps):
    encode_webp([webp], target, fps=fps)


def image_to_video(name, *, condition=start_image, quantized=False):
    generate(
        name,
        read_requests("Animate a reference image with Wan2.1.", image_conditioned=True),
        condition,
        save_video,
        prompt="5",
        negative="6",
        shift="8",
        sampler="9",
        output="11",
        quantized=quantized,
    )


def text_to_video(name, *, npu_solver=False):
    generate(
        name,
        read_requests("Generate a video from a prompt with Wan2.1."),
        prompt="4",
        negative="5",
        shift="7",
        sampler="8",
        npu_solver=npu_solver,
        output="11",
    )


def save_lossless(webp, target, fps):
    encode_ffv1([webp], target, fps=fps, ffmpeg=imageio_ffmpeg.get_ffmpeg_exe())


def animate_with_lora(name, condition=start_image):
    generate(
        name,
        read_requests(
            "Animate a reference image with Wan2.1 and a LoRA.", image_conditioned=True
        ),
        condition,
        save_lossless,
        prompt="5",
        negative="6",
        shift="8",
        sampler="10",
        output="12",
    )
