# One-to-All 1.3B on MetaX C500

One-to-All animates a reference image from a pose sequence. The shared
A100 inference uses BF16, 30 denoising steps, seed 42 and image and pose
guidance of 2.5 and 1.5. Each evaluation clip has 41 frames at 672 × 384
and 24 fps.
[Author code](https://github.com/ssj9596/One-to-All-Animation/tree/b3c9d886c93c43e767b995e93968708ee2d410cb) ·
[Model weights](https://huggingface.co/MochunniaN1/One-to-All-1.3b_2/tree/ca7559df87ca932818f704972b0b738a2e312a37)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node. Put
`pose.mp4`, `image_input.png`, `pose_input.png` and `mask_input.png`
in a control directory under the mounted output directory.

```sh
tianyi/platforms/MUXI_C500/one_to_all_13b/run.sh \
  --control-dir /outputs/controls/sample_00_bike-packing_00000 \
  --output-dir /outputs/generated
```

The [DAVIS evaluator](../../../../evaluation/one_to_all_davis/README.md)
prepares the same 15 controls used on A100. It scores 11 raw frames per
clip with the WanPose body PCK proxy at 0.1 of the bounding-box diagonal.

```sh
python3 -m evaluation.one_to_all_davis.evaluate_MUXIC500
```
