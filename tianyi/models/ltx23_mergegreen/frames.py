"""Select source frames for the MergeGreen guide."""

from tianyi.models.video_frames import decode_frames, video_stream

FRAME_COUNT = 97
MASK = slice(16, 81)


def select_frames(path, indices):
    stream = video_stream(path)
    unique = sorted(set(indices))
    select = "+".join(f"eq(n\\,{i})" for i in unique)
    frames = decode_frames(path, stream["width"], stream["height"], f"select={select}")
    return zip(unique, frames, strict=True)
