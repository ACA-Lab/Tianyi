"""Generate images with MKLAN XXX NSFW Pony on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.mklan_xxx_nsfw_pony.infer", run_name="__main__")
