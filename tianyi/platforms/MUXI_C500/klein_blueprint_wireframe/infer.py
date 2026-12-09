"""Run FLUX.2 Klein Blueprint Wireframe on MetaX C500."""

from pathlib import Path

from tianyi.models.klein_blueprint_wireframe import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
