"""Run the official VBench-I2V judges on the recorded fixture subset."""

import argparse
import json
import math
import os
from collections import Counter
from functools import partial
from pathlib import Path

from ._judge_assets import prepare_judges

DIMENSIONS = (
    "i2v_subject",
    "i2v_background",
    "camera_motion",
    "subject_consistency",
    "background_consistency",
    "aesthetic_quality",
    "imaging_quality",
    "temporal_flickering",
    "motion_smoothness",
    "dynamic_degree",
)


def decode_all_frames(video):
    import decord

    reader = decord.VideoReader(str(video), num_threads=1)
    if not len(reader):
        raise ValueError(f"No frames in {video}")
    for start in range(0, len(reader), 8):
        batch = list(range(start, min(start + 8, len(reader))))
        if len(reader.get_batch(batch).asnumpy()) != len(batch):
            raise ValueError(f"Incomplete frame batch in {video}")
    return len(reader)


def summarize(
    raw, annotations, metric_name="vbench_i2v_macro_mean_10", dimensions=DIMENSIONS
):
    scores = {}
    counts = {}
    for name in dimensions:
        expected = Counter(
            Path(row["video_list"][0]).name
            for row in annotations
            if name in row["dimension"]
        )
        score = float(raw[name][0])
        # Camera motion also returns an intermediate breakdown by camera direction.
        actual = Counter(Path(row["video_path"]).name for row in raw[name][-1])
        if actual != expected or not expected or not math.isfinite(score):
            raise ValueError(f"Incomplete VBench-I2V result for {name}")
        scores[f"vbench_{name}"] = score
        counts[name] = len(expected)
    scores[metric_name] = sum(scores.values()) / len(dimensions)
    return {**scores, "dimension_sample_counts": counts}


def main(device="cuda", *, clip_device=None):
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric-name")
    parser.add_argument(
        "--fixtures", type=Path, default=Path(__file__).with_name("fixtures.json")
    )
    parser.add_argument("--expected-frames", type=int)
    parser.add_argument("--device", default=device)
    parser.add_argument("--gpu-background", action="store_true")
    parser.add_argument("--disable-tf32", action="store_true")
    parser.add_argument("--exclude-camera-motion", action="store_true")
    parser.add_argument(
        "--guardrail-refusal", help="Fixture refused in the recorded proxy"
    )
    args = parser.parse_args()
    if args.disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    dimensions = DIMENSIONS
    metric_name = args.metric_name or "vbench_i2v_macro_mean_10"
    if args.exclude_camera_motion:
        dimensions = tuple(name for name in DIMENSIONS if name != "camera_motion")
        metric_name = args.metric_name or "vbench_i2v_macro_mean_9_proxy"
    outputs = Path("/outputs")
    work = outputs / "vbench"
    videos = work / "official_videos"
    videos.mkdir(parents=True, exist_ok=True)
    spec = json.loads(args.fixtures.read_text())
    fixtures = spec["fixtures"]
    sample_count = spec.get("sample_count", 15)
    annotations = json.loads((outputs / "annotations.json").read_text())
    if len(fixtures) != sample_count or len(annotations) != sample_count:
        raise ValueError(
            f"VBench-I2V requires {sample_count} condition images and annotations"
        )
    scored = []
    refusals = {}
    for fixture, annotation in zip(fixtures, annotations):
        if (
            annotation["prompt_en"],
            annotation["image_name"],
            annotation["dimension"],
        ) != (
            fixture["prompt"],
            fixture["image_name"],
            fixture.get("dimensions", list(DIMENSIONS)),
        ):
            raise ValueError(
                f"Annotation differs from frozen row {fixture['source_manifest_row']}"
            )
        fixture_id = fixture["fixture_id"]
        video = outputs / "videos" / (fixture_id + ".mp4")
        if fixture_id == args.guardrail_refusal:
            refusal = video.with_suffix(".refusal.txt")
            if video.exists() or not refusal.is_file():
                raise ValueError(f"Expected a native prompt refusal for {fixture_id}")
            message = refusal.read_text().strip()
            if not message.startswith(
                f"Cosmos Guardrail detected unsafe text in the prompt: {fixture['prompt']}."
            ):
                raise ValueError(f"Refusal evidence differs for {fixture_id}")
            refusals[fixture_id] = message
            continue
        frames = decode_all_frames(video)
        if args.expected_frames is not None and frames != args.expected_frames:
            raise ValueError(
                f"{video.name} has {frames} frames, expected {args.expected_frames}"
            )
        alias = videos / (fixture.get("video_alias", fixture["prompt"]) + "-0.mp4")
        if not alias.is_symlink():
            alias.symlink_to(video)
        annotation["video_list"] = [str(alias)]
        scored.append(annotation)
    if args.guardrail_refusal and not refusals:
        raise ValueError(f"Unknown refused fixture {args.guardrail_refusal}")
    selected = work / "vbench_i2v_full_info.json"
    selected.write_text(json.dumps(scored, ensure_ascii=False, indent=2) + "\n")
    # VBench resolves its 1:1 crops and DreamSim ensemble relative to the process cwd.
    os.chdir(work)
    crop_dir = work / "vbench2_beta_i2v/data/crop/1-1"
    crop_dir.parent.mkdir(parents=True, exist_ok=True)
    if not crop_dir.is_symlink():
        crop_dir.symlink_to(outputs / "inputs", target_is_directory=True)
    torch.set_num_threads(8)
    with prepare_judges(work):
        if args.device == "cpu":
            import dreamsim

            # The official I2V judges leave DreamSim's CUDA default implicit.
            dreamsim.dreamsim = partial(dreamsim.dreamsim, device="cpu")

        from vbench2_beta_i2v import VBenchI2V

        class FrozenVBenchI2V(VBenchI2V):
            def build_full_info_json(self, *args, **kwargs):
                return self.full_info_dir

        def evaluate(device, name, subset):
            evaluator = FrozenVBenchI2V(device, str(selected), str(work))
            evaluator.evaluate(
                str(videos),
                name=name,
                dimension_list=subset,
                local=True,
                resolution="1-1",
            )
            return json.loads((work / f"{name}_eval_results.json").read_text())

        primary = dimensions
        if clip_device is not None:
            clip = ("background_consistency", "aesthetic_quality")
            primary = tuple(key for key in dimensions if key not in clip)
        if args.gpu_background:
            primary = tuple(
                name for name in dimensions if name != "background_consistency"
            )
        raw = evaluate(args.device, "vbench_i2v", primary)
        if clip_device is not None:
            raw.update(evaluate(clip_device, "vbench_i2v_clip", clip))
            (work / "vbench_i2v_eval_results.json").write_text(json.dumps(raw))
        if args.gpu_background:
            raw.update(
                evaluate("cuda", "vbench_i2v_background", ("background_consistency",))
            )
    metrics = {
        **summarize(raw, scored, metric_name, dimensions),
        "decodable_rate": 1.0,
        "videos": len(scored),
    }
    if refusals:
        metrics["guardrail_refusals"] = refusals
    if args.exclude_camera_motion:
        metrics["vbench_camera_motion"] = None
    (outputs / "vbench_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
