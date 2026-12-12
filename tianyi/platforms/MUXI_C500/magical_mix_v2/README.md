# MagicalMix v2 on MetaX C500

MagicalMix v2 is a Stable Diffusion 1.5 checkpoint for anime and soft
illustrations. C500 follows the
[A100 settings](../../../models/magical_mix_v2/config.json) for 512 × 512
images, 20 DPM2 ancestral steps and guidance 7. Both platforms use the
checkpoint's VAE and a separate CLIP encoder, all in FP16.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated render node and use the shared
`tianyi:muxic500` image. The first run downloads the
[checkpoint](https://huggingface.co/mekabu/MagicalMix_v2/tree/8154b4bf3b9798bed2d71c50645222a6b0a526f0),
[CLIP files](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c)
and [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/v1-inference.yaml).

```sh
bash tianyi/platforms/MUXI_C500/magical_mix_v2/run.sh \
  --prompt 'a fox among wildflowers, soft illustration' --seed 42 \
  --output /outputs/magical_mix_v2/fox.png
```

## Evaluation

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with the same GPU seeds 42–141 as A100.

C500 scored 0.71875 (75/80 single-object and 10/20 two-object prompts).
A100 scored 0.69375 (79/80 single-object and 8/20 two-object prompts).

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model magical_mix_v2
```
