"""Evaluate LTX-Video spatial upscaling on DAVIS 2017."""

from evaluation.ascend910b import evaluate

if __name__ == "__main__":
    paths = {"ltxv_spatial_upscaler": "/opt/sd1:/opt/sd15:/opt/pixart:/opt/comfy"}
    evaluate("davis_spatial_upscale", list(paths), "davis", python_paths=paths)
