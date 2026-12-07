"""Generate CelebA-HQ Mask 64 samples with Score SDE VE on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.scoresdeve_ema_celeba_hq_mask64.infer",
        run_name="__main__",
        alter_sys=True,
    )
