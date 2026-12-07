# Stable Diffusion Logo Fine-Tune on MetaX C500

This Stable Diffusion checkpoint generates logo concepts from text. C500 reuses the A100 FP16 pipeline and uses eager attention in CLIP. Both platforms use 512 × 512 output, 50 PNDM steps, guidance 7.5, and a seeded CPU generator. [Published checkpoint](https://huggingface.co/nicky007/stable-diffusion-logo-fine-tuned/tree/b1ca5cc7fa85f2b4acb6f31650bcb1729ff73a64)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/logo_finetune/run.sh \
  --prompt 'a simple line-art logo of a mountain and a pine tree' \
  --seed 42 --output /outputs/logo.png
```

## Evaluation

Mean category accuracy was **0.64375** on both C500 and A100 over the same 100 GenEval prompts. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model logo_finetune
```
