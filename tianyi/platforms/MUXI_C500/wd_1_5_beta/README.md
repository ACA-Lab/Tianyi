# Waifu Diffusion 1.5 Beta on MetaX C500

Waifu Diffusion 1.5 Beta generates anime-style images from text. The C500
entry uses the [A100 settings](../../../models/wd_1_5_beta/config.json)
for FP16 inference at 768 × 768 with 40 PNDM steps and guidance 7. The
launcher enables the A100 random stream on C500. CLIP processes two copies
of each prompt and returns the first embedding.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the [Beta checkpoint](https://huggingface.co/waifu-diffusion/wd-1-5-beta/tree/ec880c81e8b8e6c5a8385b277d4512ee49e068dc)
and the [Anime2 VAE](https://huggingface.co/hakurei/waifu-diffusion-v1-4/blob/6b239e9a5f0cdeba45131cde0fade1753179da4f/vae/kl-f8-anime2.ckpt).

```bash
tianyi/platforms/MUXI_C500/wd_1_5_beta/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts and device seeds 42–141. The mean category score was 0.73125
on C500 and 0.7125 on A100.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wd_1_5_beta
```
