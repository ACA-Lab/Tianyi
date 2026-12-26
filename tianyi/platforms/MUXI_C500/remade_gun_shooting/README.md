# Remade Gun-Shooting on MetaX C500

This Remade adapter animates a reference image with Wan2.1 I2V.
The workflow uses the scaled FP8 checkpoint with FP16 denoising
and BF16 VAE decoding. It generates 33 frames at 480 × 320 and
8 fps using 30 Euler steps, the simple schedule and guidance 6.
[Adapter](https://huggingface.co/Remade-AI/Gun-Shooting/tree/f550e62c10ad9a25dbab34df34094ccc60b98de3)

Run from the repository root with the shared C500 image and an
allocated render node. The launcher downloads the pinned weights.

Example input · [bear.jpg](../../../models/remade_gun_shooting/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/remade_gun_shooting/run.sh \
  --image /workspace/tianyi/models/remade_gun_shooting/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/sample.mp4
```

The fixed VBench I2V run uses 15 reference images with their original
prompts and scores ten dimensions on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_gun_shooting
```

[Evaluation](../../../../evaluation/vbench_i2v/README.md)
