"""Generate the WBench clips and score first-turn navigation on one 910B."""

import argparse
from functools import cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.run_megasam import compute_stride, extract_frames

from evaluation.wbench_navigation.ascend910b.depth import DepthEstimator
from evaluation.wbench_navigation.ascend910b.track import track
from evaluation.wbench_navigation.evaluate import evaluate
from evaluation.wbench_navigation.generate import generate_cases
from tianyi.models.hunyuan_gamecraft.infer import generate
from tianyi.platforms.Ascend_910B.hunyuan_gamecraft.infer import configure
from tianyi.platforms.Ascend_910B.hunyuan_gamecraft.ops import setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/outputs/wbench"))
    output = parser.parse_args().output.resolve()

    configure()
    generate_cases(output, generate=partial(generate, launcher=()))
    setup(42)
    get_estimator = cache(DepthEstimator)

    def track_video(video, pose, weights):
        depths = get_estimator(weights / "megasam")
        stride, fps, effective = compute_stride(video, 15)
        with TemporaryDirectory(dir=output) as work:
            frames = Path(work) / "frames" / video.stem
            if extract_frames(video, frames, stride) != 33:
                raise ValueError(f"Expected 33 frames in {video}")
            depths(frames)
            track(frames, weights / "megasam", pose, stride, fps, effective)

    evaluate(output, track=track_video)


if __name__ == "__main__":
    main()
