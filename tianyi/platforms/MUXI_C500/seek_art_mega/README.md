# seek.art MEGA on MetaX C500

seek.art MEGA is a Stable Diffusion model for generating images from text. C500 reuses the A100 loader and the published Diffusers components in FP16. Both platforms generate 512 × 512 images with 50 DDIM steps, guidance 7.5, and a seeded CPU generator. [Published model](https://huggingface.co/coreco/seek.art_MEGA/tree/99f2cc89b15c566d941c627938894d932ee45150)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/seek_art_mega/run.sh \
  --prompt 'an oil painting of a harbor at sunrise' --seed 42 --output /outputs/harbor.png
```

## Evaluation

The C500 and A100 acceptance runs both scored **0.74375** on the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model seek_art_mega
```
