"""Run the author FLUX.1 Kontext try-on workflow with PuLID."""

import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import folder_paths
import nodes
import numpy as np
import torch
from comfy_extras.nodes_edit_model import ReferenceLatent
from comfy_extras.nodes_flux import FluxGuidance, FluxKontextImageScale
from filelock import FileLock
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from torch.hub import download_url_to_file, get_dir

from tianyi.models.image_to_image import read_requests
from tianyi.models.insightface_models import extract_pack

from .preprocess import ReferencePreprocessor


def prepare_assets(root, config):
    facexlib = Path(get_dir()) / "checkpoints" / "facexlib"
    facexlib.mkdir(parents=True, exist_ok=True)
    for name, source in config["assets"].items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if "url" in source:
            cached = facexlib / dest.name
            with FileLock(str(cached) + ".lock"):
                if not cached.exists():
                    download_url_to_file(
                        source["url"], cached, hash_prefix=source["sha256"]
                    )
        else:
            cached = hf_hub_download(**source)
        dest.symlink_to(cached)
    extract_pack(root / "insightface", **config["face_pack"])
    folder_paths.models_dir = str(root)
    for category in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(
            category, str(root / category), is_default=True
        )


def image_tensor(image):
    return torch.from_numpy(np.asarray(image).astype(np.float32) / 255).unsqueeze(0)


class KontextTryOn:
    def __init__(self, config):
        from pulid_flux import NODE_CLASS_MAPPINGS as pulid

        model = nodes.UNETLoader().load_unet(
            "flux1-dev-kontext_fp8_scaled.safetensors", "default"
        )[0]
        for lora in config["loras"]:
            model = nodes.LoraLoaderModelOnly().load_lora_model_only(
                model, lora["filename"], lora["strength"]
            )[0]
        self.model = model
        self.clip = nodes.DualCLIPLoader().load_clip(
            "clip_l.safetensors", "t5xxl_fp8_e4m3fn.safetensors", "flux", "default"
        )[0]
        self.vae = nodes.VAELoader().load_vae("ae.sft")[0]
        self.apply_identity = partial(
            pulid["ApplyPulidFlux"]().apply_pulid_flux,
            self.model,
            pulid["PulidFluxModelLoader"]().load_model("pulid_flux_v0.9.1.safetensors")[
                0
            ],
            pulid["PulidFluxEvaClipLoader"]().load_eva_clip()[0],
            pulid["PulidFluxInsightFaceLoader"]().load_insightface("CUDA")[0],
        )

    @torch.inference_mode()
    def generate(self, reference, person, prompt, seed, width, height, sampling):
        context = FluxKontextImageScale().scale(image_tensor(reference))[0]
        latent = nodes.VAEEncode().encode(self.vae, context)[0]
        text = nodes.CLIPTextEncode().encode(self.clip, prompt)[0]
        positive = ReferenceLatent().append(text, latent)[0]
        positive = FluxGuidance().append(positive, sampling["guidance"])[0]
        negative = nodes.ConditioningZeroOut().zero_out(text)[0]
        model = self.apply_identity(
            image_tensor(person),
            sampling["pulid_weight"],
            sampling["pulid_start"],
            sampling["pulid_end"],
        )[0]
        empty = nodes.EmptyLatentImage().generate(width, height, batch_size=1)[0]
        sampled = nodes.KSampler().sample(
            model,
            seed,
            sampling["steps"],
            sampling["cfg"],
            sampling["sampler_name"],
            sampling["scheduler"],
            positive,
            negative,
            empty,
            denoise=sampling["denoise"],
        )[0]
        decoded = nodes.VAEDecode().decode(self.vae, sampled)[0][0]
        return Image.fromarray(
            (decoded.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        )


def read_image(path, mode):
    with Image.open(path) as image:
        return image.convert(mode)


def main():
    requests = read_requests(__doc__, image_count=3)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    torch.set_num_threads(4)
    preprocessor = ReferencePreprocessor(
        snapshot_download(**config["garment_segmenter"])
    )
    with TemporaryDirectory() as directory:
        prepare_assets(Path(directory), config)
        pipeline = KontextTryOn(config)
        for request in requests:
            person, mask, garment = [
                read_image(path, mode)
                for path, mode in zip(
                    request["image"], ("RGB", "L", "RGB"), strict=True
                )
            ]
            ref, width, height = preprocessor.prepare(person, mask, garment)
            image = pipeline.generate(
                ref,
                person,
                request["prompt"],
                request["seed"],
                width,
                height,
                config["sampling"],
            )
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            image.save(output)


if __name__ == "__main__":
    main()
