"""Generate MotionPro image-to-video clips on MetaX C500."""

from tianyi.models.motionpro.infer import main

if __name__ == "__main__":
    main(reuse_augmentation=True)
