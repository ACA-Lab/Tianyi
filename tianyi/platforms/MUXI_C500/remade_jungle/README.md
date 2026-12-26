# Remade Jungle on MetaX C500

Remade Jungle is a Wan2.1 image-to-video adapter for jungle
transformations. The workflow uses the 14B scaled FP8 checkpoint
with FP16 denoising and a BF16 VAE. It generates 17 frames at
512 × 512 and 8 fps using 30 Euler steps, the simple schedule and CFG 6.

Run from the repository root with the shared C500 image and an allocated
render node. The launcher downloads the pinned base weights and adapter.
[Adapter](https://huggingface.co/Remade-AI/Jungle/tree/2f46f5e10ae0a944dd866dcf3d691c937ae27bfb)

Example input · [bear.jpg](../../../models/remade_jungle/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/remade_jungle/run.sh \
  --image /workspace/tianyi/models/remade_jungle/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/jungle.mp4
```

The frozen VBench evaluation uses the original 15 prompts and reference
images to measure general image-to-video performance.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_jungle
```

[Evaluation](../../../../evaluation/vbench_i2v/README.md)
