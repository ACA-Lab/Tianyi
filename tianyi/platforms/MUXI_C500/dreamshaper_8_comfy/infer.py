"""Generate images with DreamShaper 8 through ComfyUI on MetaX C500."""

from functools import partial

from tianyi.models.dreamshaper_8_comfy import infer

if __name__ == "__main__":
    infer.run_text_workflow = partial(
        infer.run_text_workflow,
        server_module="tianyi.platforms.MUXI_C500.dreamshaper_8_comfy.server",
    )
    infer.main()
