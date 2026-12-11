"""Generate the frozen SSAE motions on MetaX C500."""

from evaluation.hy_motion_ssae.generate import main
from tianyi.platforms.MUXI_C500.hy_motion_1_0.infer import load_model

if __name__ == "__main__":
    main(load_pipeline=load_model)
