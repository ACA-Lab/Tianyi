# AnimateDiff Motion Adapter v1.5-3 on MetaX C500

AnimateDiff adds motion to the Realistic Vision image model. The launcher
reuses the A100 pipeline with FP16 weights, 25 Euler ancestral steps and
guidance 7.5. It writes 16 frames at 384 × 384 and 10 fps.
The first run downloads the
[FP16 motion adapter](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5-3/tree/2e8139b1d1269fd8a21deb96ad19455e187692eb),
[Realistic Vision base](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE/tree/1e9f017a7b1eaefb63a1900ea6c5953d2739fd21)
and [MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root.

```sh
bash tianyi/platforms/MUXI_C500/animatediff_motion_v15_3/run.sh \
  --prompt 'A fishing boat at sunset' --seed 42 \
  --output /outputs/animatediff_motion_v15_3/sample.mp4
```

The [VBench T2V evaluator](../../../../evaluation/vbench_t2v/README.md) uses
the same 15 prompts and seeds as A100 and scores all 16 dimensions on CPU.
The archived C500 score was 0.661493, compared with 0.652487 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_motion_v15_3
```
