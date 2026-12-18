"""Generate images with UnfilteredAI NSFW-gen v2.1 on MetaX C500."""

from pathlib import Path

from tianyi.models.unfilteredai_gen_v2_1 import infer

if __name__ == "__main__":
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
