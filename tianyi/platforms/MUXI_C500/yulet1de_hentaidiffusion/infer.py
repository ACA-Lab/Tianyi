"""Generate images with Yulet1de HentaiDiffusion on MetaX C500."""

from pathlib import Path

from tianyi.models.yulet1de_hentaidiffusion import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
