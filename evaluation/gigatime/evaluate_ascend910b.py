"""Score GigaTIME predictions on the paired COMET patches."""

from evaluation.gigatime.evaluate import main

if __name__ == "__main__":
    main(ascend=True)
