"""Run Cosmos Predict2 14B on a single MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.cosmos_predict2_14b_t2i import infer as reference
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(reference.load_pipeline, text_device="cuda:0"),
        Path(reference.__file__).with_name("config.json"),
        __doc__,
    )
