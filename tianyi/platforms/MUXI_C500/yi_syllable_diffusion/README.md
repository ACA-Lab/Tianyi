# Yi Syllable Diffusion on MetaX C500

This [DDPM checkpoint](https://huggingface.co/pratik220704/yi-syllable-diffusion) generates 64 × 64 grayscale Yi syllable glyphs. C500 reuses the A100 inference entry and the published weights, with FP32 and 50 DDIM denoising steps.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/yi_syllable_diffusion/run.sh --seed 42 --output-dir /outputs/yi_syllable_diffusion
```

The [evaluation](../../../../evaluation/nuosu_sil/README.md) compares 100 outputs against 1,165 glyphs rendered from Nuosu SIL 2.300. The archived KID was 0.137961 on C500 and 0.137617 on A100.

```sh
python3 -m evaluation.nuosu_sil.evaluate_MUXIC500
```
