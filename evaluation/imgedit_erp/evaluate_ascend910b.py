"""Evaluate 50 projected ImgEdit panoramas on Ascend 910B."""

import os

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    os.environ["TIANYI_ASCEND_PYTHONPATH"] = "/opt/tianyi/erp-projection"
    main(benchmark="imgedit_erp", ascend=True)
