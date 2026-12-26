"""Generate a portrait with the Kolors FaceID Plus adapter."""

from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from diffusers import AutoencoderKL, EulerDiscreteScheduler
from huggingface_hub import snapshot_download
from insightface.app import FaceAnalysis
from kolors.models.modeling_chatglm import ChatGLMModel
from kolors.models.tokenization_chatglm import ChatGLMTokenizer
from kolors.models.unet_2d_condition import UNet2DConditionModel
from kolors.pipelines.pipeline_stable_diffusion_xl_chatglm_256_ipadapter_FaceID import (
    StableDiffusionXLPipeline,
)
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from tianyi.models.image_to_image import run_cli
from tianyi.models.insightface_models import extract_pack
from tianyi.platforms.MLU_590.precision import set_precision


class KolorsTokenizer(ChatGLMTokenizer):
    def _pad(self, *args, padding_side=None, **kwargs):
        if padding_side is not None:
            self.padding_side = padding_side
        return super()._pad(*args, **kwargs)


def load_pipeline(config, *, face_root):
    set_precision()
    torch.set_num_threads(4)
    base = Path(snapshot_download(**config["base"]))
    adapter = Path(snapshot_download(**config["adapter"]))
    fp16 = {"variant": "fp16", "local_files_only": True, "torch_dtype": torch.float16}
    pipe = StableDiffusionXLPipeline(
        vae=AutoencoderKL.from_pretrained(
            base / "vae", **{**fp16, "torch_dtype": torch.float32}
        ).float(),
        text_encoder=ChatGLMModel.from_pretrained(
            str(base / "text_encoder"), **fp16
        ).half(),
        tokenizer=KolorsTokenizer.from_pretrained(
            str(base / "tokenizer"), local_files_only=True
        ),
        unet=UNet2DConditionModel.from_pretrained(base / "unet", **fp16).half(),
        scheduler=EulerDiscreteScheduler.from_pretrained(
            base / "scheduler", local_files_only=True
        ),
        face_clip_encoder=CLIPVisionModelWithProjection.from_pretrained(
            str(adapter / "clip-vit-large-patch14-336"),
            torch_dtype=torch.float16,
            local_files_only=True,
            ignore_mismatched_sizes=True,
        ).half(),
        face_clip_processor=CLIPImageProcessor(size=336, crop_size=336),
        force_zeros_for_empty_prompt=False,
    ).to("mlu:0")
    pipe.enable_model_cpu_offload(device="mlu:0")
    pipe.load_ip_adapter_faceid_plus(
        str(adapter / "ipa-faceid-plus.bin"), device="mlu:0"
    )
    pipe.set_face_fidelity_scale(0.8)
    pipe.vae.config.force_upcast = True

    pack = config["face_model"]
    extract_pack(
        face_root,
        pack,
        filenames={
            "1k3d68.onnx",
            "2d106det.onnx",
            "genderage.onnx",
            "glintr100.onnx",
            "scrfd_10g_bnkps.onnx",
        },
    )
    detector = FaceAnalysis(
        name=pack,
        root=str(face_root),
        providers=["CPUExecutionProvider"],
    )
    detector.prepare(ctx_id=-1, det_size=(640, 640))
    return pipe, detector


@lru_cache(maxsize=1)
def face_inputs(detector, path):
    with Image.open(path) as source:
        image = source.convert("RGB")
    faces = detector.get(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    if not faces:
        raise ValueError(f"No face detected in {path}")
    face = max(faces, key=lambda item: np.prod(item.bbox[2:] - item.bbox[:2]))
    left, top, right, bottom = face.bbox.astype(float)
    x, y = (left + right) / 2, (top + bottom) / 2
    radius = max(right - left, bottom - top) * 0.55
    crop = image.crop((x - radius, y - radius, x + radius, y + radius)).resize(
        (336, 336)
    )
    embedding = torch.from_numpy(face.embedding[None]).to("mlu:0", dtype=torch.float16)
    return crop, embedding


@torch.inference_mode()
def generate(runtime, request, sampling):
    pipe, detector = runtime
    crop, embedding = face_inputs(detector, request["image"])
    image = pipe(
        prompt=request["prompt"],
        generator=torch.Generator("mlu:0").manual_seed(request["seed"]),
        face_crop_image=[crop],
        face_insightface_embeds=embedding,
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        run_cli(
            partial(load_pipeline, face_root=Path(directory)),
            generate,
            Path(__file__).resolve().parents[3]
            / "models/kolors_faceid_plus/config.json",
            __doc__,
        )
