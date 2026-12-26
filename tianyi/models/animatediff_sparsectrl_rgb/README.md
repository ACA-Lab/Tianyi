# AnimateDiff SparseCtrl RGB

The RGB reference is center-cropped to 384 × 384 and conditions frame zero at strength 1. The model uses 25 DPM-Solver++ steps with Karras sigmas and renders 16 frames at 10 fps on one A100. [Publisher’s model](https://huggingface.co/guoyww/animatediff-sparsectrl-rgb/tree/b8003d681d813c095e459b9141122894daff2d13) · [Sampling settings](config.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/animatediff_sparsectrl_rgb/run.sh --image /workspace/tianyi/models/animatediff_sparsectrl_rgb/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/animatediff_sparsectrl_rgb/sample.mp4
```

The VAE uses a separate seed for the reference images, so their order matters. With that seed fixed, the 15-video evaluation scored **0.739921** across 10 VBench dimensions. [Evaluation protocol and dataset](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model animatediff_sparsectrl_rgb
```
