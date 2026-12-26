"""Compare MLU590 CHScore with VBench motion-smoothness preferences."""

from evaluate import main

if __name__ == "__main__":
    main(
        runner="tianyi/platforms/MLU_590/chronomagic_chscore/run.sh",
        model="chronomagic_chscore",
    )
