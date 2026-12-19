"""Use MLU streams for ComfyUI weight transfers."""

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    from comfy import model_management

    current = model_management.current_stream
    create = model_management.new_stream

    def current_stream(device):
        if getattr(device, "type", None) == "mlu":
            return torch.mlu.current_stream(device)
        return current(device)

    def new_stream(device):
        if getattr(device, "type", None) != "mlu":
            return create(device)
        stream = torch.mlu.Stream(device=device, priority=0)
        stream.as_context = torch.mlu.stream
        return stream

    model_management.current_stream = current_stream
    model_management.new_stream = new_stream


if __name__ == "__main__":
    run(prepare)
