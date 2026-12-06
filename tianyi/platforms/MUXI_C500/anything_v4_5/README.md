# Anything v4.5 on MetaX C500

Anything v4.5 is a Stable Diffusion checkpoint for anime-style images. C500 and A100 share the same FP16 Diffusers weights and inference entry point. Both use 512 × 512 output, 50 PNDM steps, guidance 7.5, an empty negative prompt, and a seeded CPU generator. [Published checkpoint](https://huggingface.co/ckpt/anything-v4.5/tree/68d1da2982aa16fd052a5d43be13e08c0efc32b5)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned pipeline files from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/anything_v4_5/run.sh \
  --prompt 'an anime illustration of a village by a lake' --seed 42 --output /outputs/village.png
```

## Evaluation

Mean category accuracy over the same 100 GenEval prompts was **0.7375** on C500 and **0.74375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_v4_5
```
