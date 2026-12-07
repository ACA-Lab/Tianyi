"""Generate anime illustrations with AniFlatMix v2 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.aniflatmix_v2.infer", run_name="__main__", alter_sys=True)
