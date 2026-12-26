"""Generate CogVideoX1.5 camera-motion videos on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.cogvideox_camera_motion.infer", run_name="__main__")
