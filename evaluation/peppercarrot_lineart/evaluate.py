"""Evaluate reference-guided coloring on 50 Pepper&Carrot AnyLine inputs."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="peppercarrot_lineart", dataset_profile="a100-cu124-anyline")
