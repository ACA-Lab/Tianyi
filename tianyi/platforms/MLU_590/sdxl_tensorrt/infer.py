"""Generate with the published SDXL TensorRT graphs on MLU590."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch
from diffusers import AutoencoderKL, EulerDiscreteScheduler
from huggingface_hub import snapshot_download
from onnx2torch import convert
from PIL import Image
from transformers import CLIPTokenizer

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import initial_noise
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/sdxl_tensorrt/config.json"


def load_clip(path):
    graph = onnx.load(path, load_external_data=False)
    # SDXL uses the residual from the penultimate CLIP block as token embeddings.
    layers = [
        int(match[1])
        for node in graph.graph.node
        if (match := re.search(r"/text_model/encoder/layers\.(\d+)/", node.name))
    ]
    name = f"/text_model/encoder/layers.{max(layers) - 1}/Add_1"
    (node,) = (n for n in graph.graph.node if n.name == name and n.op_type == "Add")
    output = node.output[0]
    info = {value.name: value for value in graph.graph.value_info}
    if output not in info:
        inferred = onnx.shape_inference.infer_shapes(graph)
        info = {value.name: value for value in inferred.graph.value_info}
    graph.graph.output.append(info[output])
    return convert(graph).eval().to("mlu:0")


def load_unet(source):
    # ONNX shape inference writes next to the graph and its external weights.
    with TemporaryDirectory(dir="/outputs") as tmp:
        for path in source.iterdir():
            (Path(tmp) / path.name).symlink_to(path)
        return convert(Path(tmp) / "model.onnx").eval().to("mlu:0")


def encode(clip, tokenizer, prompt):
    outputs = []
    for text in (prompt, ""):
        tokens = tokenizer(
            [text],
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        outputs.append(clip(tokens.input_ids.to("mlu:0", torch.int32)))
    positive, negative = outputs
    hidden = torch.cat((negative[1], positive[1])).half()
    pooled = torch.cat((negative[0], positive[0])).half()
    return hidden, pooled


class SDXL:
    def __init__(self, config):
        set_precision()
        base = download_files(**config["base"])
        graphs = Path(snapshot_download(**config["onnx"])) / "sdxl-1.0-base"
        self.clip = load_clip(graphs / "clip.opt/model.onnx")
        self.clip_2 = load_clip(graphs / "clip2.opt/model.onnx")
        self.tokenizer = CLIPTokenizer.from_pretrained(base / "tokenizer")
        self.tokenizer_2 = CLIPTokenizer.from_pretrained(base / "tokenizer_2")
        self.unet = load_unet(graphs / "unetxl.opt")
        self.scheduler = EulerDiscreteScheduler.from_pretrained(base / "scheduler")
        self.vae = (
            AutoencoderKL.from_pretrained(
                base / "vae", variant="fp16", torch_dtype=torch.float32
            )
            .eval()
            .to("mlu:0")
        )

    def sample(self, prompt, seed, width, height, num_inference_steps, guidance_scale):
        self.scheduler.set_timesteps(num_inference_steps, device="mlu:0")
        generator = torch.Generator("mlu:0").manual_seed(seed)
        latents = initial_noise(
            (1, 4, height // 8, width // 8),
            generator=generator,
            device="mlu:0",
            dtype=torch.float32,
        )
        latents *= self.scheduler.init_noise_sigma
        second, pooled = encode(self.clip_2, self.tokenizer_2, prompt)
        first, _ = encode(self.clip, self.tokenizer, prompt)
        hidden = torch.cat((first, second), dim=-1)
        time_ids = torch.tensor(
            [[height, width, 0, 0, height, width]] * 2,
            dtype=torch.float16,
            device="mlu:0",
        )
        for step in self.scheduler.timesteps:
            inputs = self.scheduler.scale_model_input(
                torch.cat((latents, latents)), step
            )
            prediction = self.unet(
                inputs.float(), step.float().view(1), hidden, pooled, time_ids
            )
            negative, positive = prediction.chunk(2)
            guided = negative + guidance_scale * (positive - negative)
            latents = self.scheduler.step(
                guided, step, latents, generator=generator
            ).prev_sample
        scaled = (1.0 / self.vae.config.scaling_factor) * latents
        image = self.vae.decode(scaled.float()).sample[0]
        pixels = ((image + 1) * 255 / 2).clamp(0, 255).round().byte()
        return Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())


@torch.inference_mode()
def generate(pipe, prompt, *, seed, **sampling):
    # The TensorRT runner warms up once per request and resets the seed.
    pipe.sample(prompt, seed, **sampling)
    return pipe.sample(prompt, seed, **sampling)


if __name__ == "__main__":
    run_cli(SDXL, CONFIG, __doc__, generate=generate)
