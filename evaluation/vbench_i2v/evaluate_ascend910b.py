"""Generate 15 image-conditioned videos on Ascend 910B and score VBench I2V on CPU."""

from evaluation.vbench_t2v.evaluate_ascend910b import evaluate

if __name__ == "__main__":
    evaluate(image_conditioned=True)
