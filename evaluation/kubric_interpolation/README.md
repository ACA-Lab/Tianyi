# Kubric endpoint interpolation

The evaluation uses the first and last frames of 15 fixed clips from the
[GeometryCrafter benchmark](https://huggingface.co/datasets/MotionCrafterevaluation/GeometryCrafter-benchmark/tree/f1f27d3e986794c872fb4d5309ad0a0a9819cc8a).
For reference position `i`, it compares generated frame `round(i * 80 / 17)`.
It averages RGB PSNR over the 16 interior frames of each clip and then across
all clips. The archived scores were 15.5869 dB on A100 and 15.7357 dB on C500.

Run the A100 evaluation with four GPUs.

```sh
GPU_ID=0,1,2,3 python3 -m evaluation.kubric_interpolation.evaluate
```

For C500, set the four render nodes as described in the
[C500 inference guide](../../tianyi/platforms/MUXI_C500/morphic_frames_to_video/README.md).

```sh
python3 -m evaluation.kubric_interpolation.evaluate_MUXIC500
```
