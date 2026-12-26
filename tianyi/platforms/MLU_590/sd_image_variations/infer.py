"""Generate an image variation on MLU590."""

from functools import partial

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd_image_variations.infer import CONFIG, generate, load_pipeline
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        generate,
        CONFIG,
        __doc__,
        prompt_required=False,
    )
