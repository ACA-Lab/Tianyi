"""Generate images with DiGIT's two autoregressive stages."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

SOURCE = Path("/opt/tianyi/digit")
REPO = "DAMO-NLP-SG/DiGIT"
REVISION = "5c4c40aa960745fdad3c2c41ebaba42c245e058c"
CHECKPOINTS = (
    "outputs/base_8k_stage1/checkpoints/checkpoint_last.pt",
    "outputs/base_8k_stage2_400epoch/checkpoints/checkpoint_last.pt",
)
CODEBOOK = "dataset/ILSVRC2012/dinov2_base_short_224_l3/km_8k.npy"
DINO = "dinov2_vitb14_reg4_pretrain.pth"


def download_weights(work):
    (work / "config").symlink_to(SOURCE / "config")
    models = work / "models"
    models.mkdir()
    dino_checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / DINO
    if not dino_checkpoint.exists():
        dino_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            f"https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/{DINO}",
            str(dino_checkpoint),
            hash_prefix="73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71",
        )
    (models / DINO).symlink_to(dino_checkpoint)
    vqgan = hf_hub_download(
        "zideliu/vqgan",
        "vqgan_jax_strongaug.ckpt",
        revision="de74b2f6f43373e79d33123c49a15442e0bacfdb",
    )
    (models / "vqgan_jax_strongaug.ckpt").symlink_to(vqgan)
    codebook = work / CODEBOOK
    codebook.parent.mkdir(parents=True)
    codebook.symlink_to(hf_hub_download(REPO, CODEBOOK, revision=REVISION))
    (codebook.parent.parent / "dino_short_224_l3").symlink_to(codebook.parent)
    return [hf_hub_download(REPO, file, revision=REVISION) for file in CHECKPOINTS]


def run_stage(work, stage, input_dir, weights, image_dir, *, device_type):
    shards = 2 if stage == 1 else 3
    visibility = f"{device_type.upper()}_VISIBLE_DEVICES"
    device = getattr(torch, device_type)
    devices = os.environ.get(
        visibility, ",".join(map(str, range(device.device_count())))
    ).split(",")
    vocab = ("-1", "8192") if stage == 1 else ("8192", "1024")
    subset = "val" if stage == 1 else "generate-val"
    params = (
        ["--max-len-b", "300", "--sampling-topk", "200", "--augmentation", "noaug"]
        if stage == 1
        else ["--max-len-b", "600", "--sampling-topp", "0.8"]
    )
    generator = (
        "fairseq_cli.generate"
        if device_type == "cuda"
        else "tianyi.platforms.MLU_590.digit.generate"
    )
    command = [
        sys.executable,
        "-m",
        generator,
        input_dir,
        "--user-dir",
        SOURCE / "fairseq_user",
        "--task",
        f"image_generation_stage{stage}",
        "--source-vocab-size",
        vocab[0],
        "--target-vocab-size",
        vocab[1],
        "--path",
        weights,
        "--gen-subset",
        subset,
        "--seed",
        "42",
        "--batch-size",
        "1",
        "--required-batch-size-multiple",
        "1",
        "--fp16",
        "--min-len",
        "256",
        "--sampling",
        "--temperature",
        "1.0",
        "--beam",
        "1",
        "--num-shards",
        str(shards),
        *params,
    ]
    root = work / f"stage{stage}"

    def run(shard, device):
        target = root / f"shard_{shard}"
        env = {
            **os.environ,
            visibility: device,
            "IMG_SAVE_DIR": str(image_dir),
        }
        subprocess.run(
            [*command, "--shard-id", str(shard), "--results-path", target],
            cwd=work,
            env=env,
            check=True,
        )
        return target / f"generate-{subset}.txt"

    # Each device handles one shard at a time.
    with ThreadPoolExecutor(max_workers=min(shards, len(devices))) as executor:
        results = []
        for start in range(0, shards, len(devices)):
            wave = range(start, min(start + len(devices), shards))
            results.extend(executor.map(run, wave, devices))
    return results


def merge_stage1(paths, merged):
    records = []
    for path in paths:
        for line in path.read_text().splitlines():
            if line.startswith("D-"):
                sample_id, _, tokens = line[2:].split("\t", maxsplit=2)
                records.append((int(sample_id), tokens))
    records.sort()
    if not records or [sample for sample, _ in records] != list(range(len(records))):
        raise ValueError("DiGIT stage 1 did not produce a contiguous sample sequence")
    merged.write_text("".join(tokens + "\n" for _, tokens in records))


def main(*, device_type="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, required=True, help="ImageFolder classes"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="digit-", dir=args.output_dir) as temporary:
        work = Path(temporary).resolve()
        stage1_weights, stage2_weights = download_weights(work)
        data = work / "dataset" / "ILSVRC2012"
        (data / "val").symlink_to(args.input_dir.resolve())
        images = work / "images"
        images.mkdir()
        first = run_stage(
            work, 1, data, stage1_weights, images, device_type=device_type
        )
        second = work / "stage1"
        merge_stage1(first, second / "generate-val.codecs")
        run_stage(work, 2, second, stage2_weights, images, device_type=device_type)
        for path in images.glob("*_pred.png"):
            shutil.move(path, args.output_dir / path.name)


if __name__ == "__main__":
    main()
