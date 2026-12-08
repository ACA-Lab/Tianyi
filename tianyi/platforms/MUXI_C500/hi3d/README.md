# Hi3D on MetaX C500

Hi3D produces a 16-frame orbit from a single image. The first stage generates 512 × 512 frames and the second refines them to 1024 × 1024. Both use 25 Euler EDM steps per stage and write at 8 fps. [Author code](https://github.com/yanghb22-fdu/Hi3D-Official) · [Model weights](https://huggingface.co/hbyang/Hi3D/tree/612f0bee1f12dfc376b23f62748a88378356fd82)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node, and put the input image in the directory mounted as `/outputs`.

```sh
bash tianyi/platforms/MUXI_C500/hi3d/run.sh \
  --image /outputs/input.png --output-dir /outputs/hi3d --elevation 0 --seed 42
```

The [GSO evaluation](../../../../evaluation/hi3d_gso/README.md) compares five orbit frames with their approximate held-out camera views using PSNR and SSIM.

```sh
python3 -m evaluation.hi3d_gso.evaluate_MUXIC500
```
