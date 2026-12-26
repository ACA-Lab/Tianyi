# Yi Syllable Diffusion on MLU590

This unconditional diffusion model generates grayscale 64 × 64 Yi syllable images. It uses the published scheduler for 50 denoising steps and the qualified CPU approximation of the CUDA Philox initial noise. [Model](https://huggingface.co/pratik220704/yi-syllable-diffusion)

## Inference

```sh
tianyi/platforms/MLU_590/yi_syllable_diffusion/run.sh --seed 42 --output-dir /outputs/yi_syllable_diffusion
```

## Evaluation

```sh
python3 evaluation/clean_fid/evaluate_MLU590.py --model yi_syllable_diffusion
```

The scorer compares 100 generated images with 1,165 glyphs rendered from Nuosu SIL 2.300. KID measures the image distributions across the two typefaces. [Nuosu SIL](https://software.sil.org/nuosu/)
