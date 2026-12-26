# Hi3D on MetaX C500

Hi3D produces a 16-frame orbit from a single image. The first stage generates 512 × 512 frames and the second refines them to 1024 × 1024. Both use 25 Euler EDM steps per stage and write at 8 fps. [Author code](https://github.com/yanghb22-fdu/Hi3D-Official) · [Model weights](https://huggingface.co/hbyang/Hi3D/tree/612f0bee1f12dfc376b23f62748a88378356fd82)

## Inference

[Build the shared image and select a C500](../README.md#setup).
Place the same object photo used in the [A100 example](../../../models/hi3d/README.md)
at `outputs/object.png`.

```sh
bash tianyi/platforms/MUXI_C500/hi3d/run.sh \
  --image /outputs/object.png --elevation 5 --seed 42 --output-dir /outputs/hi3d
```

The two stages save `first.mp4` and `second.mp4` under `outputs/hi3d/`.

## Evaluation

Both platforms read each camera elevation and seed from the same
[GSO views](../../../../evaluation/hi3d_gso/fixtures.json).
The [GSO evaluation](../../../../evaluation/hi3d_gso/README.md) compares five orbit frames with their approximate held-out camera views using PSNR and SSIM.

```sh
python3 -m evaluation.hi3d_gso.evaluate_MUXIC500
```
