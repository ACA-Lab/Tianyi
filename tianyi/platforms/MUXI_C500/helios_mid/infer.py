"""Generate a Helios-Mid video on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.helios_mid import infer

if __name__ == "__main__":
    infer.run_cli(
        partial(infer.load_pipeline, pipeline_class=infer.HeliosPyramidPipeline),
        Path(infer.__file__).with_name("config.json"),
        save_video=infer.write_truncated_video,
    )
