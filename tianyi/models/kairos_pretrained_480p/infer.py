"""Generate 480p videos with Kairos 4B Pretrained."""

from pathlib import Path

from tianyi.models.kairos_runtime import run

if __name__ == "__main__":
    run(
        Path(__file__).with_name("config.json"),
        __doc__,
        recover_awq=True,
        warmup=True,
    )
