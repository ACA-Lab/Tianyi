"""Run FLUX.2 Klein RefControl Pose on MetaX C500."""

from runpy import run_module

import peft.tuners.lora.model as lora

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_module("tianyi.models.klein_refcontrol_pose.infer", run_name="__main__")
