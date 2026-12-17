# Pokémon DDPM 64 on MLU590

[Pokémon DDPM 64](https://huggingface.co/schdoel/sd-class-Pokemon-64) generates 32 × 32 RGB images from noise. The loader downloads the UNet and scheduler from the revision pinned in the [A100 configuration](../../../models/pokemon_ddpm_64/config.json). Sampling uses FP32 and 1,000 DDPM steps.

## Inference

```bash
bash tianyi/platforms/MLU_590/pokemon_ddpm_64/run.sh --seed 42 --count 4 --output-dir /outputs/pokemon
```

Each image has its own seed. This command writes four PNGs to `outputs/pokemon/` with seeds 42–45.

## Evaluation

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model pokemon_ddpm_64
```

MLU590 generates 100 samples in batches of four using seeds 42–141. The [Gen IX evaluator](../../../../evaluation/pokemon_genix/) downloads 240 Pokémon HOME sprites from PokeAPI and computes FID and KID on CPU, as in the A100 run.

The 64 release contains the same 32 × 32 UNet weights and scheduler as [Pokémon DDPM 32](../pokemon_ddpm_32/). On A100, 20 independently generated PNGs matched that release byte for byte, so the reference score uses its 100-image batch. MLU590 generated all 100 images independently for each release.
