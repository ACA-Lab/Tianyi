"""Generate an image from a face mesh and a caption on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.controlnet_mediapipe_face.infer", run_name="__main__")
