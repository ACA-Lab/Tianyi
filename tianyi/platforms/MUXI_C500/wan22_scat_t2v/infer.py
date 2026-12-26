"""Generate Wan 2.2 ScatMaster V2 videos on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.wan22_scat_t2v.infer", run_name="__main__")
