"""Generate a scene from a subject reference with ZenCtrl on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.zenctrl.infer", run_name="__main__")
