"""Run ATI image and trajectory conditioning on one MetaX C500."""

from tianyi.models.ati.infer import main

if __name__ == "__main__":
    main(gpu_count=1)
