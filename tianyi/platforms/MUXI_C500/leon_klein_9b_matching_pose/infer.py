"""Run the shared Klein 9B pose-transfer inference on MetaX C500."""

from runpy import run_module

from peft.tuners.lora import model as peft_lora


def no_bitsandbytes():
    return False


if __name__ == "__main__":
    # Load the BF16 adapter without the CUDA-only bitsandbytes backend.
    peft_lora.is_bnb_available = no_bitsandbytes
    peft_lora.is_bnb_4bit_available = no_bitsandbytes
    run_module(
        "tianyi.models.leon_klein_9b_matching_pose.infer",
        run_name="__main__",
        alter_sys=True,
    )
