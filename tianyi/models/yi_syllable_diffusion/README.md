# Yi Syllable Diffusion

Generate grayscale 64 × 64 Yi syllable images on one A100 with the author’s DDPM and 50 denoising steps. [Model](https://huggingface.co/pratik220704/yi-syllable-diffusion)

```sh
GPU_ID=0 bash tianyi/models/yi_syllable_diffusion/run.sh --seed 42 --output-dir /outputs/yi_syllable_diffusion
```

The archived evaluation compared 100 outputs to the 1,165 standardized Yi syllables rendered from Nuosu SIL 2.300. Clean-FID KID was **0.13761681600765308**. The evaluator samples 100 subsets of 50 images per group and reports FID as a secondary metric. This measures cross-font image distributions. [Nuosu SIL](https://software.sil.org/nuosu/)

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model yi_syllable_diffusion
```
