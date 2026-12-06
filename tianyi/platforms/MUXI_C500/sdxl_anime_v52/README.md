# SDXL Anime V5.2 on MetaX C500

SDXL Anime V5.2 is a text-to-image checkpoint for anime illustrations. C500 and A100 share the FP16 loader and the checkpoint's SDXL text encoders and tokenizers. Both use 1024 × 1024 output, 25 Euler Ancestral steps, guidance 7.0, and the same negative prompt. C500 uses MACA's A100-compatible CUDA generator. [Published checkpoint](https://huggingface.co/bdsqlsz/stable-diffusion-xl-anime-V5/tree/094e4ca7b4a3ad6ba7a408a0fd347c53e5e49094)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the checkpoint and SDXL text components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/sdxl_anime_v52/run.sh \
  --prompt 'an anime illustration of a coastal town at dusk' \
  --seed 42 --output /outputs/coastal-town.png
```

## Evaluation

Mean category accuracy over the same 100 GenEval prompts was **0.7500** on C500 and **0.74375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_anime_v52
```
