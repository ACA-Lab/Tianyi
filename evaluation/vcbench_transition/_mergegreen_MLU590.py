"""Run the shared transition metric with the MLU590 generator."""

from evaluation.vcbench_transition.evaluate import main

if __name__ == "__main__":
    main(model="tianyi.platforms.MLU_590.ltx23_mergegreen.infer")
