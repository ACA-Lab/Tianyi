"""Generate images with NVIDIA Qwen-Image-Flash on MetaX C500."""

from functools import partial
from itertools import chain

from accelerate import hooks

from tianyi.models.qwen_image_flash.infer import CONFIG, load_pipeline
from tianyi.models.text_to_image import run_cli


def prepare_offload(pipe):
    # Keep weights in host memory so each denoising step avoids rereading the checkpoint.
    for model in (pipe.vae, pipe.text_encoder, pipe.transformer):
        for tensor in chain(model.parameters(), model.buffers()):
            tensor.data = tensor.detach().clone()

    hooks.set_module_tensor_to_device = partial(
        hooks.set_module_tensor_to_device, clear_cache=False
    )


if __name__ == "__main__":
    run_cli(partial(load_pipeline, before_offload=prepare_offload), CONFIG, __doc__)
