# Stable Diffusion Pokémon on MetaX C500

Stable Diffusion Pokémon generates creature illustrations from text.
C500 and A100 use the published Diffusers checkpoint in FP16 with
512 × 512 output, 50 PNDM steps, guidance scale 7.5 and a seeded CPU generator.
[Published checkpoint](https://huggingface.co/lambda/sd-pokemon-diffusers/tree/0e06bf46e55daafe3f19b16943492e3505c62030)

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads the
weights from Hugging Face. C500 tiles the UNet projections and keeps the CPU noise generator.

```sh
bash tianyi/platforms/MUXI_C500/sd_pokemon/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/sd_pokemon/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_pokemon
```
