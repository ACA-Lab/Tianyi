# One-to-All 1.3B

Example input · [pose-control](pose-control/)

The bundled control folder contains an illustrated character, a foreground mask and a synthetic pose sequence.

```sh
tianyi/models/one_to_all_13b/run.sh --control-dir /workspace/tianyi/models/one_to_all_13b/pose-control --output-dir /outputs/generated
python3 -m evaluation.one_to_all_davis.evaluate
```

The control directory contains `pose.mp4`, `image_input.png`, `pose_input.png`, and `mask_input.png`. The evaluation command prepares these inputs from the DAVIS validation archive. The archived A100 run generated 41 frames per sample at 672 × 384 and 24 fps using BF16, 30 steps, seed 42, and image/pose guidance of 2.5/1.5. [Author code](https://github.com/ssj9596/One-to-All-Animation/tree/b3c9d886c93c43e767b995e93968708ee2d410cb) · [Weights](https://huggingface.co/MochunniaN1/One-to-All-1.3b_2/tree/ca7559df87ca932818f704972b0b738a2e312a37)

Run `M001292-one-to-all-davisval15-20261124` scored **0.04618884927708457** on the WanPose estimated-control body PCK@0.1 proxy. [Evaluation protocol](../../../evaluation/one_to_all_davis/README.md)
