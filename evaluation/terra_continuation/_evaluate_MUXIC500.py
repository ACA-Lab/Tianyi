"""Run the Terra continuation benchmark with the C500 video runtime."""

from evaluation.terra_continuation.evaluate import main
from tianyi.platforms.MUXI_C500.terra.infer import configure_video

if __name__ == "__main__":
    configure_video()
    main()
