"""Animate a reference image with a sequence of pose maps."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from animation.modules.attention_processor import AnimationAttnProcessor
from animation.modules.attention_processor_normalized import (
    AnimationIDAttnNormalizedProcessor,
)
from animation.modules.face_model import FaceModel
from animation.modules.id_encoder import FusionFaceId
from animation.modules.pose_net import PoseNet
from animation.modules.unet import UNetSpatioTemporalConditionModel
from animation.pipelines.inference_pipeline_animation import InferenceAnimationPipeline
from diffusers import AutoencoderKLTemporalDecoder, EulerDiscreteScheduler
from diffusers.models.attention_processor import XFormersAttnProcessor
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from tianyi.models.video_diffusion import write_video


def configure_attention(unet):
    channels = unet.config.block_out_channels
    weights = unet.state_dict()
    processors = {}
    for name in unet.attn_processors:
        if "temporal_transformer_blocks" in name:
            processors[name] = XFormersAttnProcessor()
            continue
        if "transformer_blocks" not in name:
            continue
        block = name.split(".")
        if block[0] == "mid_block":
            hidden_size = channels[-1]
        elif block[0] == "up_blocks":
            hidden_size = channels[-1 - int(block[1])]
        else:
            hidden_size = channels[int(block[1])]
        if name.endswith("attn1.processor"):
            processors[name] = AnimationAttnProcessor(
                hidden_size=hidden_size, cross_attention_dim=None, rank=128
            )
        else:
            layer = name.removesuffix(".processor")
            processor = AnimationIDAttnNormalizedProcessor(
                hidden_size=hidden_size,
                cross_attention_dim=unet.config.cross_attention_dim,
                rank=128,
            )
            processor.load_state_dict(
                {
                    f"id_to_{key}.weight": weights[f"{layer}.to_{key}.weight"]
                    for key in "kv"
                },
                strict=False,
            )
            processors[name] = processor
    unet.set_attn_processor(processors)


def load_pipeline(checkpoint, device):
    base = checkpoint / "stable-video-diffusion-img2vid-xt"
    feature_extractor = CLIPImageProcessor.from_pretrained(
        base, subfolder="feature_extractor"
    )
    scheduler = EulerDiscreteScheduler.from_pretrained(base, subfolder="scheduler")
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        base, subfolder="image_encoder"
    )
    vae = AutoencoderKLTemporalDecoder.from_pretrained(base, subfolder="vae")
    unet = UNetSpatioTemporalConditionModel.from_pretrained(
        base, subfolder="unet", low_cpu_mem_usage=True
    )
    pose_net = PoseNet(noise_latent_channels=unet.config.block_out_channels[0])
    face_encoder = FusionFaceId(
        cross_attention_dim=1024,
        id_embeddings_dim=512,
        clip_embeddings_dim=1024,
        num_tokens=4,
    )
    face_model = FaceModel(checkpoint)
    configure_attention(unet)
    for name, module in (
        ("pose_net", pose_net),
        ("face_encoder", face_encoder),
        ("unet", unet),
    ):
        state = torch.load(checkpoint / "Animation" / f"{name}.pth", map_location="cpu")
        module.load_state_dict(state)
    for module in (vae, image_encoder, unet, pose_net, face_encoder):
        module.requires_grad_(False)
    pipe = InferenceAnimationPipeline(
        vae=vae,
        image_encoder=image_encoder,
        unet=unet,
        scheduler=scheduler,
        feature_extractor=feature_extractor,
        pose_net=pose_net,
        face_encoder=face_encoder,
    )
    return pipe.to(device=device, dtype=torch.float16), face_model


def face_embedding(face_model, source):
    helper = face_model.face_helper
    helper.clean_all()
    image = cv2.cvtColor(cv2.imread(str(source)), cv2.COLOR_BGR2RGB)
    faces = face_model.app.get(image)
    if faces:
        return max(
            faces,
            key=lambda face: (face.bbox[2] - face.bbox[0])
            * (face.bbox[3] - face.bbox[1]),
        ).embedding
    helper.read_image(image)
    helper.get_face_landmarks_5(only_center_face=True)
    helper.align_warp_face()
    if helper.cropped_faces:
        return face_model.handler_ante.get_feat(helper.cropped_faces[0])
    return np.zeros(512)


def load_poses(args, checkpoint, size):
    if args.author_poses:
        archive = hf_hub_download(
            repo_id=checkpoint["repo_id"],
            revision=checkpoint["revision"],
            filename="inference.zip",
        )
        with ZipFile(archive) as poses:
            return [
                Image.open(BytesIO(poses.read(f"inference/case-1/poses/frame_{i}.png")))
                .convert("RGB")
                .resize(size)
                for i in range(16)
            ]
    files = sorted(
        args.poses.glob("frame_*.png"), key=lambda path: int(path.stem.split("_")[1])
    )
    if not files:
        raise ValueError("pose directory must contain frame_<number>.png files")
    return [Image.open(path).convert("RGB").resize(size) for path in files]


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--requests", type=Path)
    pose_inputs = parser.add_mutually_exclusive_group(required=True)
    pose_inputs.add_argument("--poses", type=Path)
    pose_inputs.add_argument("--author-poses", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.output is None:
            parser.error("--image requires --output")
        requests = [vars(args)]

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    sampling = config["sampling"]
    poses = load_poses(
        args, config["checkpoint"], (sampling["width"], sampling["height"])
    )
    pipe, face_model = load_pipeline(
        Path(snapshot_download(**config["checkpoint"])), device
    )
    for request in requests:
        source = request["image"]
        with Image.open(source) as image:
            reference = image.convert("RGB")
        frames = pipe(
            image=reference,
            image_pose=poses,
            num_frames=len(poses),
            generator=torch.Generator(device).manual_seed(request["seed"]),
            validation_image_id_ante_embedding=face_embedding(face_model, source),
            **sampling,
        ).frames[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(frames, output, config["output_fps"])


if __name__ == "__main__":
    main()
