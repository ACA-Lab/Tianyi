# AnimateDiff SparseCtrl Scribble on MetaX C500

SparseCtrl animates a text prompt with three line drawings that guide frames 0,
8, and 15. C500 uses the same Realistic Vision base, AnimateDiff motion adapter,
motion LoRA, and SparseCtrl weights as A100. The FP16 pipeline generates a
16-frame clip at 512 × 288 and 8 fps with 25 denoising steps and guidance 7.5.
[SparseCtrl weights](https://huggingface.co/guoyww/animatediff-sparsectrl-scribble/tree/e684fe698719a84cd874620f4f4aa6bbdced7178)

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the allocated render
node. The launcher
downloads the pinned weights on first use.

Example inputs · [avatar-line.png](../../../models/animatediff_sparsectrl_scribble/avatar-line.png) · [avatar-line-mid.png](../../../models/animatediff_sparsectrl_scribble/avatar-line-mid.png) · [avatar-line-end.png](../../../models/animatediff_sparsectrl_scribble/avatar-line-end.png)

```sh
bash tianyi/platforms/MUXI_C500/animatediff_sparsectrl_scribble/run.sh \
  --scribbles /workspace/tianyi/models/animatediff_sparsectrl_scribble/avatar-line.png \
              /workspace/tianyi/models/animatediff_sparsectrl_scribble/avatar-line-mid.png \
              /workspace/tianyi/models/animatediff_sparsectrl_scribble/avatar-line-end.png \
  --prompt 'A cartoon character waves.' \
  --seed 42 --output /outputs/ride.mp4
```

The DAVIS evaluation rebuilds the contours from public masks and compares the
decoded videos against 240 paired reference frames. Follow the
[DAVIS protocol](../../../../evaluation/davis_scribble/README.md#compare-both-runs-with-the-same-decoder)
to score both sets of videos with the same FFmpeg version.

```sh
python3 -m evaluation.davis_scribble.evaluate_MUXIC500 --model animatediff_sparsectrl_scribble
```
