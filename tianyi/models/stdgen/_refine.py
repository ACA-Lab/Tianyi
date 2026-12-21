"""Seed the upstream refinement process before loading SAM and the mesh."""

import os
import runpy

from accelerate.utils import set_seed

if __name__ == "__main__":
    set_seed(int(os.environ["STDGEN_SEED"]))
    runpy.run_path("/opt/tianyi/stdgen/infer_refine.py", run_name="__main__")
