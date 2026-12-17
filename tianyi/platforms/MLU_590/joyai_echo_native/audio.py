"""Write the stereo track with the PCM conversion used by torchaudio 2.6."""

import subprocess


def save_combined_wav(path, waveform, sample_rate):
    samples = waveform.detach().cpu().numpy().T.astype("<f4", copy=False)
    subprocess.run(
        [
            "/usr/local/ffmpeg/bin/ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            "-channel_layout",
            "stereo",
            "-i",
            "pipe:0",
            "-map",
            "0:a:0",
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            path,
        ],
        input=samples.tobytes(),
        check=True,
    )
