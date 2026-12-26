# AnimateDiff SparseCtrl RGB

[SparseCtrl RGB](https://huggingface.co/guoyww/animatediff-sparsectrl-rgb/tree/b8003d681d813c095e459b9141122894daff2d13) guides AnimateDiff with a reference image on frame zero. The pipeline center-crops the image to 384 × 384 and generates 16 frames at 10 fps on one MLU590.

## Inference

The first run downloads the [four pinned components](../../../models/animatediff_sparsectrl_rgb/config.json) from Hugging Face. For a new shared `HF_HOME`, run `python3 -m scripts.build_mlu590_sincos` once on A100 to cache the math tables used for sampling.

Example input · [bear.jpg](../../../models/animatediff_sparsectrl_rgb/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/animatediff_sparsectrl_rgb/run.sh \
  --image /workspace/tianyi/models/animatediff_sparsectrl_rgb/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model animatediff_sparsectrl_rgb
```

The [VBench I2V evaluator](../../../../evaluation/vbench_i2v/README.md) runs 15 image and prompt pairs with 25 DPM-Solver++ steps and Karras sigmas, then averages ten scores. Video seeds run from 42 to 56. The VAE samples each reference image in sequence from a separate seed shared with A100, so keep the dataset order when reproducing the full run.
