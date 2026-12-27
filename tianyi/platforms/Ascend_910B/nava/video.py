"""Mux NAVA stereo audio and RGB frames with PyAV."""

import av


def write_video(
    filename,
    video_array,
    fps,
    video_codec,
    audio_array,
    audio_fps,
    audio_codec,
    options,
):
    with av.open(str(filename), mode="w") as output:
        video = output.add_stream(video_codec, rate=int(fps))
        video.height, video.width = video_array.shape[1:3]
        video.pix_fmt = "yuv420p"
        video.options = options
        audio = output.add_stream(audio_codec, rate=audio_fps)
        audio.layout = "stereo"
        samples = av.AudioFrame.from_ndarray(
            audio_array.cpu().numpy(), format="fltp", layout="stereo"
        )
        samples.sample_rate = audio_fps
        output.mux(audio.encode(samples))
        output.mux(audio.encode())
        for frame in video_array.cpu().numpy():
            output.mux(video.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        output.mux(video.encode())
