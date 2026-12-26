# LingBot World V2 14B Q6_K on MetaX C500

LingBot World V2 animates a still image along a camera trajectory. This
workflow uses the Q6_K denoiser, Q4_K_S UMT5 encoder, and Wan 2.1 VAE. It
generates 21 frames at 336 × 336 and 16 fps with four causal sampling
steps per chunk.

Run from the repository root with the shared C500 image and an allocated
render node.

Example input · [source.jpg](../../../models/lingbot_world_v2_comfy/source.jpg)

```sh
tianyi/platforms/MUXI_C500/lingbot_world_v2_comfy/run.sh \
  --image /workspace/tianyi/models/lingbot_world_v2_comfy/source.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/lingbot-world-v2.mp4
```

The launcher downloads the pinned weights on first use.
[Model weights](https://huggingface.co/realrebelai/LingBot_World_V2_ComfyUI/tree/79be5d5f30d63327ac6020ced7f653cdbc301f49)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model lingbot_world_v2_comfy
```

The evaluator uses 15 frozen VBench pairs and scores the ten I2V dimensions
on CPU. Each clip uses the same forward-and-hold camera path.
[Evaluation](../../../../evaluation/vbench_i2v/README.md)
