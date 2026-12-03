"""Run the 50-pair PST50 editing benchmark."""

from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(benchmark="pst50", settings="pst50.json")
