"""Generate 480p videos with Kairos Robot 4B Distilled."""

from pathlib import Path

from tianyi.models.kairos_runtime import run

if __name__ == "__main__":
    run(
        Path(__file__).with_name("config.json"),
        __doc__,
        recover_awq=False,
        warmup=False,
    )
