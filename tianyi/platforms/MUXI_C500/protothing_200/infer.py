"""Generate images with ProtoThing 200 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.protothing_200.infer", run_name="__main__")
