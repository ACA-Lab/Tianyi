"""Generate sketches with Enna Sketch Style on MLU590."""

from tianyi.platforms.MLU_590.flux_lora_philox import run

if __name__ == "__main__":
    run("enna_sketch_style", __doc__)
