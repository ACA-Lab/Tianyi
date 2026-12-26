"""Generate illustrations with AOM3 HLL4 Final on MetaX C500."""

from pathlib import Path

from tianyi.models.aom3_hll4_final import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
