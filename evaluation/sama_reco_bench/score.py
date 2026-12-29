"""Score eight evenly spaced frames per generated clip against its edit prompt."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

FIXTURES = Path(__file__).with_name("fixtures.json")
FRAME_INDICES = (0, 7, 14, 21, 27, 34, 41, 48)


def video_info(video):
    if shutil.which("ffprobe") is None:
        import av
        import imageio_ffmpeg

        with av.open(str(video)) as container:
            count = container.streams.video[0].frames
        return str(count), imageio_ffmpeg.get_ffmpeg_exe()

    count = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "csv=p=0",
            video,
        ],
        text=True,
    ).strip()
    return count, "ffmpeg"


def extract_frames(video, directory):
    count, ffmpeg = video_info(video)
    if count != "49":
        raise ValueError(f"Expected 49 frames in {video}, got {count}")
    selection = "+".join(f"eq(n\\,{index})" for index in FRAME_INDICES)
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            video,
            "-vf",
            f"select='{selection}'",
            "-vsync",
            "0",
            "-q:v",
            "2",
            "-y",
            directory / "%02d.jpg",
        ],
        check=True,
    )
    return [
        directory / f"{position:02d}.jpg"
        for position in range(1, len(FRAME_INDICES) + 1)
    ]


def main(device="cuda"):
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    snapshot = snapshot_download(
        "openai/clip-vit-large-patch14",
        revision="e9dc81c5b40afe41c7c6034bd3cecac7b9d7cb0f",
        allow_patterns=[
            "config.json",
            "merges.txt",
            "model.safetensors",
            "preprocessor_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
        ],
    )
    processor = CLIPProcessor.from_pretrained(snapshot)
    model = CLIPModel.from_pretrained(snapshot, use_safetensors=True).to(device).eval()
    max_tokens = model.config.text_config.max_position_embeddings
    output = Path("/outputs")
    scores = []
    with torch.inference_mode(), TemporaryDirectory(prefix="sama-clip-") as directory:
        for row in json.loads(FIXTURES.read_text()):
            position = row["case_position"]
            video = output / "videos" / f"{position:03d}.mp4"
            paths = extract_frames(video, Path(directory))
            frames = []
            for path in paths:
                with Image.open(path) as image:
                    frames.append(image.convert("RGB"))
            text = processor(
                text=[row["prompt"]],
                padding=True,
                truncation=True,
                max_length=max_tokens,
                return_tensors="pt",
            ).to(device)
            images = processor(images=frames, return_tensors="pt").to(device)
            text_features = F.normalize(model.get_text_features(**text), dim=-1)
            image_features = F.normalize(model.get_image_features(**images), dim=-1)
            values = (image_features @ text_features.T).squeeze(-1).float().tolist()
            scores.append(
                dict(
                    case_position=position,
                    task=row["task"],
                    cosine_by_frame=dict(zip(FRAME_INDICES, values)),
                    mean_frame_text_cosine=sum(values) / len(values),
                )
            )

    means = {}
    for task in ("add", "remove", "replace", "style"):
        values = [
            row["mean_frame_text_cosine"] for row in scores if row["task"] == task
        ]
        means[task] = sum(values) / len(values)
    metrics = {
        "overall_mean_video_score": sum(row["mean_frame_text_cosine"] for row in scores)
        / len(scores),
        "per_task_mean_video_score": means,
        "per_case": scores,
    }
    (output / "clip_alignment.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    main(parser.parse_args().device)
