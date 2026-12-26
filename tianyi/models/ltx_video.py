"""Preserve ComfyUI's audio and video packets at 24 fps."""

from fractions import Fraction
from shutil import copyfile


def save_at_24fps(files, dest):
    import av

    with av.open(str(files[0])) as source:
        video = source.streams.video[0]
        if video.average_rate == 24:
            copyfile(files[0], dest)
            return

        # ComfyUI rounds frame timestamps to a 16 kHz clock.
        rounded_rates = {17: Fraction(8500, 353), 121: Fraction(3025, 126)}
        if video.average_rate != rounded_rates.get(
            video.frames
        ) or video.time_base != Fraction(1, 16000):
            raise ValueError(f"Unexpected LTX video rate {video.average_rate}")

        tick = Fraction(1, 24)
        with av.open(
            str(dest), "w", format="mp4", options={"video_track_timescale": "24000"}
        ) as output:
            streams = {}
            for stream in source.streams:
                if stream.type in ("video", "audio"):
                    target = output.add_stream_from_template(stream)
                    if stream.type == "video":
                        target.time_base = tick
                    streams[stream.index] = target
            for packet in source.demux():
                if packet.dts is None or packet.stream.index not in streams:
                    continue
                if packet.stream.type == "video":
                    time_base = packet.time_base or video.time_base
                    packet.pts = round(packet.pts * time_base / tick)
                    packet.dts = round(packet.dts * time_base / tick)
                    packet.duration = 1
                    packet.time_base = tick
                packet.stream = streams[packet.stream.index]
                output.mux(packet)
