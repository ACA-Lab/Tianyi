"""Generate four ImageDream views from a reference image on MetaX C500."""

from mv_unet import MultiViewUNetModel

from tianyi.models.multi_view_diffusion import infer as reference


def load_pipeline(config):
    pipe = reference.load_pipeline(config, unet_class=MultiViewUNetModel)
    pipe.text_encoder.config._attn_implementation = "eager"
    return pipe


if __name__ == "__main__":
    reference.main(load_pipeline)
