"""Score the frozen T2V clips with each official judge and its auxiliary annotations."""

import argparse
import json
import math
import os
from pathlib import Path

from evaluation.vbench_i2v._judge_assets import REPO, REVISION, VBENCH_FILES, link
from evaluation.vbench_i2v._score import decode_all_frames

GRIT = {"object_class", "multiple_objects", "color", "spatial_relationship"}
CLIP = {"appearance_style", "aesthetic_quality", "background_consistency"}
VIDEO_TEXT_FILES = (
    "ViCLIP/ViClip-InternVid-10M-FLT.pth",
    "ViCLIP/bpe_simple_vocab_16e6.txt.gz",
    "umt_model/l16_ptk710_ftk710_ftk400_f16_res224.pth",
)
ANNOTATION_FILES = (
    "caption_model/tag2text_swin_14m.pth",
    "grit_model/grit_b_densecap_objectdet.pth",
)


def judges(work, *, standard_annotations=True):
    import torch
    from huggingface_hub import snapshot_download

    cache = work / "judge_cache"
    files = [*VBENCH_FILES, *VIDEO_TEXT_FILES]
    if standard_annotations:
        files.extend(ANNOTATION_FILES)
    snapshot = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=files))
    os.environ["VBENCH_CACHE_DIR"] = str(cache)
    for name in files:
        link(snapshot / name, cache / name)
    link(Path("/opt/dino"), cache / "dino_model/facebookresearch_dino_main")
    torch.hub.set_dir(str(cache))
    link(
        snapshot / "dino_model/dino_vitbase16_pretrain.pth",
        cache / "checkpoints/dino_vitbase16_pretrain.pth",
    )
    if not standard_annotations:
        return
    bert = snapshot_download(
        "google-bert/bert-base-uncased",
        revision="86b5e0934494bd15c9632b12f734a8a67f723594",
        allow_patterns=[
            "model.safetensors",
            "config.json",
            "tokenizer_config.json",
            "vocab.txt",
        ],
    )
    # Both GRIT and Tag2Text resolve their upstream literal 'bert-base-uncased'.
    link(Path(bert), work / "bert-base-uncased")


def annotations(fixtures, full_info):
    groups = {}
    for fixture in fixtures:
        row = full_info[fixture["source_index"]]
        if row["prompt_en"] != fixture["prompt"]:
            raise ValueError(
                f"VBench annotation does not match {fixture['fixture_id']}"
            )
        for dim in row["dimension"]:
            groups.setdefault(dim, []).append((fixture, row))
    return groups


def color_detections(model, frames):
    import torch

    predictions = []
    with torch.no_grad():
        for frame in frames:
            if torch.is_tensor(frame):
                frame = frame.numpy()
            detections = model.run_caption_tensor(frame)[0]
            # Each caption carries the object labels for all boxes in the frame.
            pairs = [[det[0], det[2][i]] for i, det in enumerate(detections)]
            predictions.append(pairs or [["", ""]])
    return predictions


def framewise_background():
    import torch
    from vbench import background_consistency as module

    score = module.background_consistency

    class FrameEncoder:
        def __init__(self, model):
            self.model = model

        @torch.no_grad()
        def encode_image(self, frames):
            return torch.cat([self.model.encode_image(frame[None]) for frame in frames])

    def chunked(model, preprocess, video_list, device, read_frame):
        return score(FrameEncoder(model), preprocess, video_list, device, read_frame)

    module.background_consistency = chunked


def main(device="cuda", *, configure=None, incomplete_metric=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric-name", default="vbench_macro_mean_16")
    parser.add_argument("--device", default=device)
    parser.add_argument("--expected-frames", type=int)
    parser.add_argument("--match-color-boxes", action="store_true")
    parser.add_argument("--grit-device", choices=("cuda", "cpu"))
    parser.add_argument("--scene-device", choices=("cuda", "cpu"))
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--framewise-background", action="store_true")
    parser.add_argument("--omit-undefined-color", action="store_true")
    parser.add_argument(
        "--clip-on-cuda", "--clip-on-mlu", dest="clip_only", action="store_true"
    )
    parser.add_argument("--dynamic-degree-dir", type=Path)
    parser.add_argument("--cpu-dimensions", nargs="+", default=())
    args = parser.parse_args()
    output = Path("/outputs")
    work = output / "vbench"
    work.mkdir(exist_ok=True)
    fixture_path = args.fixtures or Path(__file__).with_name("fixtures.json")
    fixtures = json.loads(fixture_path.read_text())
    for row in fixtures:
        video = output / "videos" / (row["fixture_id"] + ".mp4")
        frames = decode_all_frames(video)
        if args.expected_frames is not None and frames != args.expected_frames:
            raise ValueError(
                f"Expected {args.expected_frames} frames in {video.name}, got {frames}"
            )
    os.chdir(work)
    judges(work)
    import vbench
    from vbench import VBench

    if configure is not None:
        configure()
    if args.match_color_boxes:
        from vbench import color

        color.get_dect_from_grit = color_detections
    if args.framewise_background:
        framewise_background()
    full_info = json.loads(
        Path(vbench.__file__).with_name("VBench_full_info.json").read_text()
    )
    groups = annotations(fixtures, full_info)
    scores = {}
    for dim, pairs in groups.items():
        folder = work / dim
        folder.mkdir(exist_ok=True)
        rows = []
        source_dir = output / "videos"
        if dim == "dynamic_degree" and args.dynamic_degree_dir is not None:
            source_dir = args.dynamic_degree_dir.resolve()
        for fixture, row in pairs:
            alias = folder / (row["prompt_en"] + "-0.mp4")
            video = source_dir / (fixture["fixture_id"] + ".mp4")
            if source_dir != output / "videos" and args.expected_frames is not None:
                frames = decode_all_frames(video)
                if frames != args.expected_frames:
                    raise ValueError(
                        f"Expected {args.expected_frames} frames in {video.name}, got {frames}"
                    )
            link(video, alias)
            rows.append({**row, "video_list": [str(alias)]})
        info = work / (dim + "_official_info.json")
        info.write_text(json.dumps(rows, indent=2) + "\n")
        dest = work / ("out_" + dim)
        use_cpu = dim in args.cpu_dimensions or (args.clip_only and dim not in CLIP)
        device = "cpu" if use_cpu else args.device
        if dim in GRIT:
            device = torch.device(args.grit_device or device)
        elif dim == "scene" and args.scene_device:
            device = args.scene_device
        judge = VBench(device, str(info), str(dest))
        try:
            judge.evaluate(
                str(folder),
                name=dim,
                dimension_list=[dim],
                mode="vbench_standard",
                local=True,
            )
        except ZeroDivisionError:
            if dim != "color":
                raise
            # The official color score divides by the count of clips with a target detection.
            score = None if args.omit_undefined_color else 0.0
        else:
            raw = json.loads((dest / (dim + "_eval_results.json")).read_text())
            score = float(raw[dim][0])
        if score is not None and not math.isfinite(score):
            raise ValueError(f"Non-finite VBench score for {dim}")
        scores[dim] = score
    if len(scores) != 16 or (args.fixtures is None and len(fixtures) != 15):
        raise ValueError("Incomplete VBench coverage for the frozen protocol")
    defined = [score for score in scores.values() if score is not None]
    metric = (
        incomplete_metric
        if len(defined) < 16 and incomplete_metric
        else args.metric_name
    )
    metrics = {
        **{"vbench_" + k: v for k, v in scores.items()},
        metric: sum(defined) / len(defined),
        "videos": len(fixtures),
        "decodable_rate": 1.0,
        "dimension_sample_counts": {dim: len(rows) for dim, rows in groups.items()},
    }
    (output / "vbench_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
