# One-to-All 1.3B on Ascend 910B

Animate the [example character](../../../models/one_to_all_13b/pose-control/) with the [One-to-All weights](https://huggingface.co/MochunniaN1/One-to-All-1.3b_2) and [Wan2.1 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers).

```sh
bash tianyi/platforms/Ascend_910B/one_to_all_13b/run.sh --control-dir /workspace/tianyi/models/one_to_all_13b/pose-control --output-dir /outputs/generated
```

The [DAVIS evaluation](../../../../evaluation/one_to_all_davis/) downloads the validation clips and [WanPose checkpoints](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B). It measures body PCK@0.1 on 11 frames from each of 15 clips.

```sh
python3 -m evaluation.one_to_all_davis.evaluate_ascend910b
```
