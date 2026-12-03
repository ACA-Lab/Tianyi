"""Edit an image with Boogu Image 0.1 Edit Turbo."""

from functools import partial
from pathlib import Path

from boogu.pipelines.boogu.pipeline_boogu_turbo import BooguImageTurboPipeline

from tianyi.models.boogu_image import edit_image, load_pipeline
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    load = partial(
        load_pipeline, pipeline_class=BooguImageTurboPipeline, prompt_list=True
    )
    run_cli(load, edit_image, Path(__file__).with_name("config.json"), __doc__)
