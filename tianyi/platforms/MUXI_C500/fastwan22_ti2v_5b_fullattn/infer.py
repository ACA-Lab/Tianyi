"""Generate video with FastWan2.2 TI2V-5B FullAttn on MetaX C500."""

from pathlib import Path

from tianyi.models.fastwan22_ti2v_5b_fullattn import infer
from tianyi.models.fastwan_dmd import run_cli

if __name__ == "__main__":
    run_cli(Path(infer.__file__).with_name("config.json"), __doc__)
