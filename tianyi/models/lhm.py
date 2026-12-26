"""Run the native LHM single-image pipeline with its licensed human-model priors."""

import argparse
import fcntl
import hashlib
import json
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory


def checkpoint(config):
    import requests
    from huggingface_hub import constants, hf_hub_url, snapshot_download

    hub = {"repo_id": config["repo"], "revision": config["revision"]}
    if "members" not in config:
        return Path(
            snapshot_download(
                **hub, allow_patterns=["config.json", "model.safetensors"]
            )
        )

    # The indexed native release stores its checkpoint inside an uncompressed
    # 11.6 GB tar. Fetch the two frozen members without storing a second copy.
    directory = Path(constants.HF_HUB_CACHE) / "tianyi-lhm" / config["revision"]
    if all((directory / name).is_file() for name in config["members"]):
        return directory
    directory.mkdir(parents=True, exist_ok=True)
    url = hf_hub_url(**hub, filename="LHM-1B.tar")
    # Keep the lock file in place so the shared cache always locks the same inode.
    with (directory / "download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, member in config["members"].items():
            destination = directory / name
            if destination.exists():
                continue
            if constants.HF_HUB_OFFLINE:
                raise FileNotFoundError(destination)
            start = member["offset"]
            end = start + member["size"] - 1
            temporary = directory / (name + ".partial")
            digest = hashlib.sha256()
            try:
                with requests.get(
                    url,
                    headers={"Range": f"bytes={start}-{end}"},
                    stream=True,
                    timeout=90,
                ) as response:
                    response.raise_for_status()
                    if (
                        response.status_code != 206
                        or response.headers["Content-Range"].split("/")[0]
                        != f"bytes {start}-{end}"
                    ):
                        raise OSError(
                            f"Server did not supply the requested range for {name}"
                        )
                    with temporary.open("wb") as file:
                        for chunk in response.iter_content(4 * 1024 * 1024):
                            file.write(chunk)
                            digest.update(chunk)
                if digest.hexdigest() != member["sha256"]:
                    raise ValueError(f"Unexpected contents of archive member {name}")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
    return directory


def load_native(directory, allowed_missing, *, device="cuda:0"):
    import torch
    from LHM.models.encoders.dinov2_fusion_wrapper import Dinov2FusionWrapper
    from LHM.models.modeling_human_lrm import ModelHumanLRMSapdinoBodyHeadSD3_5
    from LHM.utils.hf_hub import wrap_model_hub
    from safetensors.torch import load_file, load_model

    class CheckpointDino(Dinov2FusionWrapper):
        @staticmethod
        def _build_dinov2(model_name, modulation_dim=None):
            # Both LHM checkpoints contain the complete DINO backbone.
            return Dinov2FusionWrapper._build_dinov2(
                model_name, modulation_dim=modulation_dim, pretrained=False
            )

    class CheckpointHuman(ModelHumanLRMSapdinoBodyHeadSD3_5):
        @staticmethod
        def _encoder_fn(encoder_type):
            if encoder_type == "dinov2_fusion":
                return CheckpointDino
            return ModelHumanLRMSapdinoBodyHeadSD3_5._encoder_fn(encoder_type)

    model = wrap_model_hub(CheckpointHuman)(
        json.loads((directory / "config.json").read_text())
    )
    weights = str(directory / "model.safetensors")
    if allowed_missing:
        # The HF checkpoint leaves the pretrained encoder state in place.
        missing, unexpected = model.load_state_dict(load_file(weights), strict=False)
    else:
        missing, unexpected = load_model(model, weights, strict=False, device="cpu")
    missing = [name for name in missing if not name.startswith(tuple(allowed_missing))]
    if missing or unexpected:
        raise ValueError(
            f"Checkpoint mismatch: missing {missing}, unexpected {unexpected}"
        )
    # This upstream class changes mode in-place and returns None from train().
    model.train(False)
    return model.to(device=device, dtype=torch.float32)


def reconstruct(config, image, work, weights, *, device="cuda:0"):
    import torch
    from LHM.runners.infer import human_lrm
    from LHM.runners.infer.base_inferrer import Inferrer
    from omegaconf import OmegaConf

    # Keep the author's mesh runner and replace only its CLI/download setup.
    class LocalMeshInferrer(human_lrm.HumanLRMInferrer):
        def __init__(self):
            Inferrer.__init__(self)
            dataset = OmegaConf.load(
                human_lrm.query_model_config(config["name"])
            ).dataset
            self.cfg = OmegaConf.create(
                {
                    "model_name": str(weights),
                    "image_input": str(image),
                    "source_size": dataset.source_image_res,
                    "src_head_size": dataset.src_head_size,
                    "render_size": dataset.render_image.high,
                    "export_mesh": True,
                    "motion_seqs_dir": "None",
                    "motion_img_dir": "None",
                    "motion_img_need_mask": True,
                    "vis_motion": True,
                    "mesh_dump": str(work / "meshes"),
                    "image_dump": str(work / "images"),
                    "video_dump": str(work / "videos"),
                }
            )
            human_lrm.configure_logger(stream_level="INFO", log_level="INFO")
            self.facedetect = human_lrm.FaceDetector(
                "./pretrained_models/gagatracker/vgghead/vgg_heads_l.trcd",
                device=human_lrm.avaliable_device(),
            )
            # The frozen Multi-HMR checkpoint stores its arguments as a Namespace.
            with torch.serialization.safe_globals([argparse.Namespace]):
                self.pose_estimator = human_lrm.PoseEstimator(
                    "./pretrained_models/human_model_files/",
                    device=human_lrm.avaliable_device(),
                )
            self.parsingnet = human_lrm.SAM2Seg()
            self.model = load_native(
                weights, config["external_prefixes"], device=device
            )
            self.motion_dict = {}

    with LocalMeshInferrer() as inferrer:
        inferrer.run()
    return work / "meshes" / ("_".join(image.name.split(".")[:-1]) + ".ply")


def run(config, image, output, source, seed):
    import numpy as np
    import torch

    image, output, source = image.resolve(), output.resolve(), source.resolve()
    priors = source / "pretrained_models"
    if not (priors / "human_model_files/smplx/SMPLX_NEUTRAL.npz").is_file():
        raise FileNotFoundError(f"Place the licensed human model files under {priors}")
    if (
        "members" in config
        and not (priors / "dense_sample_points/1_20000.ply").is_file()
    ):
        raise FileNotFoundError(priors / "dense_sample_points/1_20000.ply")
    weights = checkpoint(config)
    output.parent.mkdir(parents=True, exist_ok=True)
    os.chdir(source)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_device(0)
    if "cuda_memory_fraction" in config:
        torch.cuda.set_per_process_memory_fraction(config["cuda_memory_fraction"], 0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    with TemporaryDirectory(dir=output.parent) as temporary:
        reconstruct(config, image, Path(temporary), weights).replace(output)


def run_cli(config_path, run_model=run):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="Output canonical Gaussian PLY"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_model(
        json.loads(config_path.read_text()),
        args.image,
        args.output,
        Path(os.environ["LHM_SOURCE"]),
        args.seed,
    )
