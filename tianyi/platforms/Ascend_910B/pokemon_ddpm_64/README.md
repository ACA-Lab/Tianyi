# Pokémon DDPM 64 on Ascend 910B

The 64 release uses the same U-Net and scheduler as the 32 release. Generate one 32 × 32 image with the [Hugging Face checkpoint](https://huggingface.co/schdoel/sd-class-Pokemon-64) and [A100 settings](../../../models/pokemon_ddpm_64/config.json).

```bash
bash tianyi/platforms/Ascend_910B/pokemon_ddpm_64/run.sh --seed 42 --output-dir /outputs/pokemon_ddpm_64
```

Evaluate seeds 42–141 against 240 [Generation IX sprites](https://github.com/PokeAPI/sprites/tree/1b3b7c0a538dd2226ae08d0d2f8955125075bbd4/sprites/pokemon/other/home) with PyTorch FID and KID on CPU.

```bash
python3 -m evaluation.pokemon_genix.evaluate_ascend910b --model pokemon_ddpm_64
```
