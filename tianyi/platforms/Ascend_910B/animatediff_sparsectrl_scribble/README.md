# AnimateDiff SparseCtrl Scribble on Ascend 910B

The first run downloads [SparseCtrl](https://huggingface.co/guoyww/animatediff-sparsectrl-scribble) and the [other weights](../../../models/animatediff_sparsectrl_scribble/config.json) from Hugging Face.
Save the [A100 rounding table](../../MUXI_C500/pyramid_flow_sd3/README.md#inference) as `outputs/a100-trig.npz`.

The three outlines guide frames 0, 8 and 15.

```bash
inputs=/workspace/tianyi/models/animatediff_sparsectrl_scribble
bash tianyi/platforms/Ascend_910B/animatediff_sparsectrl_scribble/run.sh \
    --scribbles "$inputs/avatar-line.png" "$inputs/avatar-line-mid.png" "$inputs/avatar-line-end.png" \
    --prompt "A cartoon character waves." --output /outputs/wave.mp4
```

Measure PSNR and SSIM on 15 [DAVIS 2017](https://davischallenge.org/davis2017/code.html) validation clips.

```bash
python3 -m evaluation.davis_scribble.evaluate_ascend910b
```
