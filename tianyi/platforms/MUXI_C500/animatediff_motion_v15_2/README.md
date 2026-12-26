# AnimateDiff Motion Adapter v1.5-2 on MetaX C500

AnimateDiff adds motion to the Realistic Vision image model. The launcher
reuses the A100 pipeline with FP32 weights, 25 DDIM steps and guidance 7.5.
It writes 16 frames at 512 × 512 and 8 fps. The first run downloads the
[motion adapter](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5-2/tree/6167b88ffe39b4441fdf2113e77b99a6f56b7906),
[Realistic Vision base](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE/tree/1e9f017a7b1eaefb63a1900ea6c5953d2739fd21)
and [EMA VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema/tree/f04b2c4b98319346dad8c65879f680b1997b204a).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root.

```sh
bash tianyi/platforms/MUXI_C500/animatediff_motion_v15_2/run.sh \
  --prompt 'A person swimming in the ocean' --seed 42 \
  --output /outputs/animatediff_motion_v15_2/sample.mp4
```

The [VBench T2V evaluator](../../../../evaluation/vbench_t2v/README.md) uses
the same 15 prompts and seeds as A100 and scores all 16 dimensions on CPU.
The archived C500 score was 0.759726, compared with 0.747763 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_motion_v15_2
```
