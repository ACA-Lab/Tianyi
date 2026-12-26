"""Write the RGB grids from NVComposer with PyAV 17."""

import av
from av.video.frame import PictureType


def write_video(filename, frames, fps, video_codec, options):
    with av.open(str(filename), "w") as output:
        stream = output.add_stream(video_codec, rate=fps)
        stream.height, stream.width = frames.shape[1:3]
        stream.pix_fmt = "yuv420p"
        stream.options = options
        for image in frames.numpy():
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pict_type = PictureType.NONE
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
