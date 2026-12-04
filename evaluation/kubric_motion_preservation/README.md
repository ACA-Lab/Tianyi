# Kubric motion preservation

```sh
python3 -m evaluation.kubric_motion_preservation.evaluate
```

The evaluation takes the first 17 frames of each of the first 15 Kubric validation videos. Per-video Farneback flow agreement counts predicted directions within 45 degrees of the conditioning clip, using a 0.5 px/frame magnitude threshold. Videos have equal weight in the final mean. [Pinned source dataset](https://huggingface.co/datasets/MotionCrafterevaluation/GeometryCrafter-benchmark/tree/f1f27d3e986794c872fb4d5309ad0a0a9819cc8a)

Archived run M000631 averaged **0.7243574184**. PSNR and SSIM in the output measure similarity to the synthetic conditioning clip.
