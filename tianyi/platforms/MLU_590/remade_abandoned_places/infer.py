"""Generate an abandoned scene with Remade Abandoned Places on two MLU590 cards."""

from tianyi.platforms.MLU_590.remade_wan_t2v import run

if __name__ == "__main__":
    run("remade_abandoned_places", __doc__, stream_rope=True)
