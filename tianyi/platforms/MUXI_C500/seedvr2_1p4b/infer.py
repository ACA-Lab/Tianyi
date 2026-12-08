"""Run the shared SeedVR2 workflow with the C500 ComfyUI runtime."""

import runpy

if __name__ == "__main__":
    runpy.run_module("tianyi.models.seedvr2_1p4b.infer", run_name="__main__")
