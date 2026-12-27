# Yi Syllable Diffusion on Ascend 910B

The [checkpoint](https://huggingface.co/pratik220704/yi-syllable-diffusion) uses 50 DDIM steps to generate a 64 × 64 grayscale glyph. Clean-FID compares 100 outputs with 1,165 glyphs rendered from [Nuosu SIL 2.300](https://software.sil.org/nuosu/).

```sh
bash tianyi/platforms/Ascend_910B/yi_syllable_diffusion/run.sh --seed 42 --output-dir /outputs/yi_syllable_diffusion
python3 -m evaluation.clean_fid.evaluate_ascend910b --model yi_syllable_diffusion
```
