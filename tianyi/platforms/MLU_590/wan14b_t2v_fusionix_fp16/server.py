"""Run the native FusioniX FP16 ComfyUI graph on MLU590."""

import torch

from tianyi.platforms.MLU_590.comfy_unipc import install
from tianyi.platforms.MLU_590.comfy_wan_attention import (
    enable_contiguous_self_attention,
)
from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.self_forcing import (
    enable_reflection_pad,
    solve_coefficients,
)

ATTENTION_SHAPE = (40, 21 * (1024 // 8) * (576 // 8) // 4, 128)
# Full weights, VAE decode workspace, attention workspace and reservations.
SMART_MEMORY_BYTES = 40_198_006_927 + 7_000 * 72 * 128 * 64 * 4 + 22 * (1 << 30)


def enable_mlu_streams(management):
    native_current = management.current_stream
    native_offload = management.get_offload_stream

    def current(device):
        if getattr(device, "type", None) == "mlu":
            return torch.mlu.current_stream(device=device)
        return native_current(device)

    def offload(device):
        if (
            getattr(device, "type", None) != "mlu"
            or management.NUM_STREAMS == 0
            or torch.compiler.is_compiling()
            or device in management.STREAMS
        ):
            return native_offload(device)
        streams = []
        for _ in range(management.NUM_STREAMS):
            stream = torch.mlu.Stream(device=device, priority=0)
            stream.as_context = torch.mlu.stream
            streams.append(stream)
        index = management.stream_counters.get(device, 0)
        management.STREAMS[device] = streams
        management.stream_counters[device] = index
        return streams[index]

    management.current_stream = current
    management.get_offload_stream = offload


def prepare():
    import comfy.model_management as management

    enable_mlu_streams(management)
    enable_contiguous_self_attention(ATTENTION_SHAPE)
    install(solve_coefficients)
    enable_reflection_pad()
    available, _ = torch.mlu.mem_get_info()
    if available >= SMART_MEMORY_BYTES:
        management.DISABLE_SMART_MEMORY = False


if __name__ == "__main__":
    run(prepare)
