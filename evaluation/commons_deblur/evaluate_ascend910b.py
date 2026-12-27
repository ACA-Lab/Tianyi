"""Evaluate Genfocus on paired Commons photos with the ImgEdit Judge."""

import os

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    os.environ["TIANYI_ASCEND_PYTHONPATH"] = (
        "/opt/tianyi/genfocus:/opt/flux:/opt/sd1:/opt/sd15"
    )
    main(benchmark="commons_deblur", ascend=True, judge_451={"genfocus_deblur"})
