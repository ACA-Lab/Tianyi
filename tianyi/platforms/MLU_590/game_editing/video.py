"""Read the five G-buffer streams and encode the relit frames with PyAV."""

import av


def load_video(path):
    with av.open(path) as source:
        return [frame.to_image().convert("RGB") for frame in source.decode(video=0)]


def save_video(frames, path, fps, quality):
    with av.open(path, mode="w", format="mp4") as output:
        stream = output.add_stream("libx264", rate=fps)
        stream.width, stream.height = frames[0].size
        stream.pix_fmt = "yuv420p"
        # Match imageio-ffmpeg's quality scale. The author uses quality 5 (CRF 25).
        stream.codec_context.options = {
            "crf": str(int((1 - quality / 10) * 51)),
            "preset": "medium",
        }
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_image(frame.convert("RGB"))):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
