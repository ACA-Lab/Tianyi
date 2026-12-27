"""Recreate the 50 degraded portraits and evaluate PMRF with ImgEdit Judge."""

import os

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    os.environ["TIANYI_ASCEND_PYTHONPATH"] = "/opt/tianyi/pmrf"
    main(benchmark="pmrf_faces", ascend=True)
