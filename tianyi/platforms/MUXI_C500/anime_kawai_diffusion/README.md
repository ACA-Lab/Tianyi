# Anime Kawai Diffusion on MetaX C500

[Anime Kawai Diffusion](https://huggingface.co/Ojimi/anime-kawai-diffusion)
generates anime illustrations from text. The C500 entry point uses the
[A100 loader](../../../models/anime_kawai_diffusion/infer.py) with an FP16
U-Net and text encoder, an FP32 VAE and CPU noise.

## Inference

[Build the shared image and select a card](../README.md#setup).
The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/anime_kawai_diffusion/run.sh \
  --prompt 'an anime illustration of a garden' --seed 42 \
  --output /outputs/anime_kawai_diffusion/garden.png
```

The 512 × 512 pipeline uses 28 DEIS steps and guidance 7.5. We interpret the
[author’s CLIP skip 2](https://huggingface.co/Ojimi/anime-kawai-diffusion/blob/2ed4e298263fa0cae5c0778e6aac303ad907503f/README.md#tips)
as `clip_skip=1` in Diffusers. The text encoder uses the penultimate layer
for the prompt and the final layer for the empty negative prompt.

## Evaluation

The [GenEval comparison](../../../../evaluation/geneval/MUXI_C500.md#anime-kawai-diffusion-on-metax-c500)
uses the first 100 prompts and seeds 42–141. The score averages the single-object
and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anime_kawai_diffusion
```
