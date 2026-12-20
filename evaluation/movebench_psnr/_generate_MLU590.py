"""Generate the 15 single-track MoveBench clips in the reference order."""

import json
from pathlib import Path

from evaluation.movebench_psnr.evaluate import prepare_inputs, source_files
from tianyi.models.wan_move_14b.infer import generate, load_model
from tianyi.platforms.MLU_590.wan_move_14b.infer import configure_mlu

OUTPUT = Path("/outputs")


def main():
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    files = [source_files(case["video_id"]) for case in cases]
    inputs = OUTPUT / "inputs"
    prepare_inputs(inputs, files)
    configure_mlu()
    model = load_model()
    for index, (case, paths) in enumerate(zip(cases, files, strict=True)):
        # The A100 workers each started with an empty negative prompt cache.
        if index in (0, 1, 4, 6, 8, 11, 13):
            model.negative_cache = None
        video, image, track, visibility = paths
        generate(
            model,
            inputs / image,
            inputs / track,
            inputs / visibility,
            case["caption"],
            case["seed"],
            OUTPUT / "generated" / Path(video).name,
        )


if __name__ == "__main__":
    main()
