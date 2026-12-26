# Stable Diffusion Pokémon on MetaX C500

Stable Diffusion Pokémon generates creature illustrations from text.
C500 and A100 use the published Diffusers checkpoint in FP16 with
512 × 512 output, 50 PNDM steps, guidance scale 7.5 and a seeded CPU generator.
[Published checkpoint](https://huggingface.co/lambda/sd-pokemon-diffusers/tree/0e06bf46e55daafe3f19b16943492e3505c62030)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/sd_pokemon/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/sd_pokemon/bench.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.11875**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd_pokemon
```
