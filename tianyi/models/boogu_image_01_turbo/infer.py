"""Generate images with Boogu Image 0.1 Turbo."""

from functools import partial
from pathlib import Path

from boogu.pipelines.boogu.pipeline_boogu_turbo import BooguImageTurboPipeline

from tianyi.models.boogu_image import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    load = partial(
        load_pipeline, pipeline_class=BooguImageTurboPipeline, prompt_list=True
    )
    run_cli(load, Path(__file__).with_name("config.json"), __doc__)
