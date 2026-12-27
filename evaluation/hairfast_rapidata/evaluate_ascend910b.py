"""Evaluate HairFastGAN on 50 Rapidata photo triples with Ascend 910B."""

import os

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    os.environ["TIANYI_ASCEND_PYTHONPATH"] = "/opt/tianyi/hairfastgan:/opt/sd15"
    main(benchmark="hairfast_rapidata", ascend=True, judge_451={"hairfastgan"})
