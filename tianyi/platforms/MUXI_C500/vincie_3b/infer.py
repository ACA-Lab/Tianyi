"""Edit one image at a time with VINCIE-3B on MetaX C500."""

from pathlib import Path

from tianyi.models.vincie_3b import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
