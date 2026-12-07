# Anime Pencil Diffusion on MetaX C500

Anime Pencil Diffusion generates pencil-style anime illustrations from text. The C500 launcher reuses the A100 FP16 pipeline and keeps the published DDIM scheduler. Both platforms use 512 × 512 output, 20 steps, guidance 7.5, and an empty negative prompt. C500 uses MACA's A100-compatible CUDA generator. [Published checkpoint](https://huggingface.co/yehiaserag/anime-pencil-diffusion/tree/3f9b86b54e092a86012df06e172f9f152c2b7edf)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/anime_pencil_diffusion/run.sh \
  --prompt 'a pencil sketch of a girl reading by a window' \
  --seed 42 --output /outputs/sketch.png
```

## Evaluation

Mean category accuracy over the same 100 GenEval prompts was **0.64375** on C500 and **0.65000** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anime_pencil_diffusion
```
