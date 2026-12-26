"""Generate a portrait conditioned on the identity of a reference face."""

from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.image_to_image import run_cli


def load_pipeline(
    config,
    *,
    face_root,
    providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
    face_context=0,
):
    import torch
    from insightface.app import FaceAnalysis

    from tianyi.models.insightface_models import extract_pack

    torch.set_num_threads(4)
    extract_pack(face_root, "buffalo_l")
    detector = FaceAnalysis(
        name="buffalo_l",
        root=str(face_root),
        providers=list(providers),
        allowed_modules=["detection", "recognition"],
    )
    detector.prepare(ctx_id=0, det_size=(640, 640))
    return load_adapter(config, device="cuda:0"), detector


def load_adapter(config, *, device):
    import torch
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline
    from huggingface_hub import hf_hub_download, snapshot_download
    from ip_adapter.ip_adapter_faceid import IPAdapterFaceID

    base = snapshot_download(**config["base"])
    vae = AutoencoderKL.from_pretrained(
        snapshot_download(**config["vae"]), torch_dtype=torch.float16
    )
    pipeline = StableDiffusionPipeline.from_pretrained(
        base,
        vae=vae,
        torch_dtype=torch.float16,
        safety_checker=None,
        feature_extractor=None,
    )
    pipeline.scheduler = DDIMScheduler.from_pretrained(
        base,
        subfolder="scheduler",
        clip_sample=False,
        timestep_spacing="linspace",
        steps_offset=1,
    )
    return IPAdapterFaceID(
        pipeline,
        hf_hub_download(**config["adapter"]),
        device=device,
        torch_dtype=torch.float16,
    )


@lru_cache(maxsize=1)
def face_embedding(detector, path):
    import numpy as np
    import torch
    from PIL import Image

    with Image.open(path) as source:
        image = np.asarray(source.convert("RGB"))[:, :, ::-1].copy()
    faces = detector.get(image)
    if not faces:
        raise ValueError(f"No face detected in {path}")
    face = max(faces, key=lambda item: np.prod(item.bbox[2:] - item.bbox[:2]))
    return torch.from_numpy(face.normed_embedding).unsqueeze(0)


def generate(runtime, request, sampling):
    import torch

    adapter, detector = runtime
    with torch.inference_mode():
        image = adapter.generate(
            faceid_embeds=face_embedding(detector, request["image"]),
            prompt=request["prompt"],
            seed=request["seed"],
            **sampling,
        )[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="faceid-") as directory:
        run_cli(
            partial(load_pipeline, face_root=Path(directory)),
            generate,
            Path(__file__).with_name("config.json"),
            __doc__,
        )
