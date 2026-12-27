import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg

from tianyi.platforms.Ascend_910B.comfy_ltx import main
from tianyi.platforms.Ascend_910B.ltx_video_combine import HANDLERS, save_silent_video


def save_video(streams, output, frame_rate):
    images, audio = streams
    samples = audio["waveform"][0].cpu()
    duration = len(images) / frame_rate
    with TemporaryDirectory() as directory:
        silent = Path(directory) / "silent.mp4"
        save_silent_video(images, silent, frame_rate)
        options = (
            f"-ar {audio['sample_rate']} -ac {samples.size(0)} -f f32le -i - "
            f"-c:v copy -c:a aac -movflags use_metadata_tags -af apad=whole_dur={duration + 1} -shortest"
        )
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                "-y",
                "-i",
                silent,
                *options.split(),
                output,
            ],
            input=samples.T.numpy().tobytes(),
            check=True,
        )


if __name__ == "__main__":
    main(
        "ltx23_runexx_workflows",
        image_node="167",
        prompt_node="352",
        prompt_key="value",
        seed_nodes=("114", "115"),
        save_node="140",
        handlers=HANDLERS,
        encode=save_video,
        output_field=("images", "audio"),
    )
