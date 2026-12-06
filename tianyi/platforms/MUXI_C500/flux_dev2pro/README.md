# FLUX Dev2Pro on MetaX C500

FLUX Dev2Pro replaces the FLUX.1-dev denoising transformer with the project's fine-tuned transformer. The C500 launcher shares the A100 pipeline, using BF16 weights and model CPU offload. Both platforms generate 1024 × 1024 images with 50 FlowMatch Euler steps, guidance 3.5, a maximum text length of 512 tokens, and a seeded CPU generator. [Published transformer](https://huggingface.co/ashen0209/Flux-Dev2Pro/tree/09a982b0fcb46e15c82f102b658dfc1e2f1109b6)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the transformer from Hugging Face and the pinned FLUX.1-dev components from ModelScope. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/flux_dev2pro/run.sh \
  --prompt 'a red panda wearing a blue scarf on a bench' --seed 42 --output /outputs/panda.png
```

## Evaluation

GenEval mean category accuracy across the same 100 prompts was **0.79375** on C500 and **0.78125** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_dev2pro
```
