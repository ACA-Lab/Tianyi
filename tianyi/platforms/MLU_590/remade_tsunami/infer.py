"""Generate video with Remade Tsunami on two MLU590 cards."""

from tianyi.platforms.MLU_590.remade_wan_t2v import run

if __name__ == "__main__":
    run("remade_tsunami", __doc__, use_a100_noise=True)
