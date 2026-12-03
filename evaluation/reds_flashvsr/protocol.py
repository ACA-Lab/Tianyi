"""REDS 027 input ranges and the first output frame retained from each window."""

WINDOWS = ((0, 41, 0), (30, 71, 7), (63, 100, 4))


def video_name(start):
    return f"window_{start:03d}_seed{42 + start}.mp4"
