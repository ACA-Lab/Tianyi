"""Edit a video with Wan2.1, FusionX and VideoCoF on one MLU590."""

from tianyi.models.videocof.infer import main

if __name__ == "__main__":
    main(workers=1)
