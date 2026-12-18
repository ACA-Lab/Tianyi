"""Generate images with Explicit Freedom WAI on MetaX C500."""

from pathlib import Path

from tianyi.models.explicit_freedom_wai import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
