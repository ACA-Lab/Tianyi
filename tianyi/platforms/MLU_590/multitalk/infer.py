"""Generate a talking-head clip with MultiTalk on MLU590."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    os.environ["PATH"] = "/opt/tianyi/multitalk/bin:" + os.environ["PATH"]
    torch.mlu.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.parent.mkdir(parents=True, exist_ok=True)

    from generate_multitalk import _parse_args, generate

    with TemporaryDirectory(prefix="multitalk-") as temporary:
        work = Path(temporary)
        model = work / "wan"
        model.mkdir()
        for group in ("base", "multitalk"):
            source = Path(snapshot_download(**config[group]))
            for name in config[group]["allow_patterns"]:
                path = model / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.symlink_to(source / name)
        wav2vec = snapshot_download(**config["wav2vec"])
        inputs = work / "inputs.json"
        inputs.write_text(
            json.dumps(
                {
                    "prompt": args.prompt,
                    "cond_image": str(args.image.resolve()),
                    "cond_audio": {"person1": str(args.audio.resolve())},
                }
            )
        )
        sys.argv = [
            sys.argv[0],
            "--task",
            "multitalk-14B",
            "--size",
            "multitalk-480",
            "--ckpt_dir",
            str(model),
            "--wav2vec_dir",
            wav2vec,
            "--input_json",
            str(inputs),
            "--audio_mode",
            "localfile",
            "--sample_steps",
            "40",
            "--frame_num",
            "49",
            "--motion_frame",
            "25",
            "--mode",
            "clip",
            "--num_persistent_param_in_dit",
            "0",
            "--base_seed",
            "42",
            "--sample_text_guide_scale",
            "5.0",
            "--sample_audio_guide_scale",
            "4.0",
            "--color_correction_strength",
            "1.0",
            "--use_teacache",
            "--save_file",
            str(work / "video"),
            "--audio_save_dir",
            str(work / "audio"),
        ]
        with torch.inference_mode():
            generate(_parse_args())
        shutil.move(work / "video.mp4", args.output)


if __name__ == "__main__":
    main()
