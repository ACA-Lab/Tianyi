"""Generate a portrait with Kolors FaceID Plus on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.kolors_faceid_plus.infer", run_name="__main__")
