"""Generate 480p videos with Kairos 4B Pretrained on MetaX C500."""

from pathlib import Path

from tianyi.models import kairos_runtime
from tianyi.models.kairos_pretrained_480p import infer as pretrained
from tianyi.platforms.MUXI_C500.kairos import configure


def main():
    configure()
    config = Path(pretrained.__file__).with_name("config.json")
    kairos_runtime.run(
        config, __doc__, recover_awq=True, warmup=True, distributed_backend="gloo"
    )


if __name__ == "__main__":
    main()
