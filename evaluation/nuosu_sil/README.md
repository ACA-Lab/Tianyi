# Nuosu SIL Yi syllables

The evaluation compares 100 glyph images from seeds 42–141 with all 1,165 standardized Yi syllables. It downloads Nuosu SIL 2.300 and renders each reference glyph on a 64 × 64 canvas. Both platforms use CPU Clean-FID with batches of 32. KID uses 100 subsets of 50 images per group with seed 20261109, and FID is reported as a secondary score. [Nuosu SIL font](https://software.sil.org/nuosu/)

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
GPU_ID=0 python3 -m evaluation.clean_fid.evaluate --model yi_syllable_diffusion
python3 -m evaluation.nuosu_sil.evaluate_MUXIC500
```
