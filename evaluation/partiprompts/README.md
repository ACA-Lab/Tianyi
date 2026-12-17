# PartiPrompts CLIPScore

The Stable Diffusion 3.5 Large evaluation downloads the 1,632 prompts in their published order and uses seeds 595 through 2,226. OpenAI CLIP ViT-L/14 scores each generated image against its prompt using cosine similarity multiplied by 100. The output directory contains the images and score distribution. [PartiPrompts](https://github.com/google-research/parti/tree/5a657978134374ce28973948331b319adef164bd) · [OpenAI CLIP](https://github.com/openai/CLIP)

```sh
python3 -m evaluation.partiprompts.evaluate_MUXIC500
```

For a [matching A100 run](../../tianyi/platforms/MUXI_C500/stable_diffusion_3_5_large/README.md#matching-a100-run),
use `dataset=partiprompts` to generate images from the same prompts and seeds.
