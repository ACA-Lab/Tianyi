"""Write AnimateDiff Motion Adapter clips on MetaX C500."""

from tianyi.models.ltxv_webp import encode_rgb_h264


def save_video(frames, output, fps):
    encode_rgb_h264(
        frames,
        frames[0].size,
        output,
        fps=fps,
        faststart=True,
        ffmpeg="/usr/bin/ffmpeg",
    )
