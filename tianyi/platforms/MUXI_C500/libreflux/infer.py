"""Generate an image with LibreFLUX on MetaX C500."""

from pathlib import Path

from tianyi.models.libreflux import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=infer.generate,
    )
