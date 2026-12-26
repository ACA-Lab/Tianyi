# Cyberpunk Anime Diffusion on MetaX C500

Cyberpunk Anime Diffusion is a Stable Diffusion checkpoint trained to generate anime-style images with cyberpunk subjects and lighting. C500 uses the shared A100 inference code and pinned FP16 weights. The benchmark uses 512 × 512 images, 50 PNDM steps, guidance 7.5, an empty negative prompt, and CPU-seeded noise. [Published checkpoint](https://huggingface.co/DGSpitzer/Cyberpunk-Anime-Diffusion/tree/2b6407002b73374e6864d3647f4eb9659bca36a9)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned weights from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/cyberpunk_anime_diffusion/run.sh \
  --prompt 'a cyclist on a neon-lit street, cyberpunk anime' --seed 42 \
  --output /outputs/cyberpunk.png
```

## Evaluation

On the same 100 GenEval prompts, the mean category accuracy was **0.6750** on C500 and **0.64375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cyberpunk_anime_diffusion
```
