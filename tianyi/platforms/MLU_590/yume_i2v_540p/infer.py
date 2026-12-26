"""Run the Yume 540p sampler on a single MLU590."""

from tianyi.models.yume_i2v_540p.infer import main

if __name__ == "__main__":
    main(gpu_count=1)
