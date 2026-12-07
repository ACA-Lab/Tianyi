# EveryJourney SDXL 0.9 on MetaX C500

EveryJourney is an SDXL fine-tune for text-to-image generation. C500 and A100 use the same FP16 checkpoint and SDXL base configuration. Both generate 1024 × 1024 images with 30 Euler steps, guidance 7.0, the same negative prompt, and a seeded GPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned checkpoint and SDXL configuration on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Model weights](https://huggingface.co/thehive/everyjourney-sdxl-0.9-finetuned/tree/31d50441951d0012287d1045754115de4f7dd0ce)

```sh
bash tianyi/platforms/MUXI_C500/everyjourney_sdxl_0_9/run.sh \
  --prompt 'a red fox beside a mountain lake at sunrise' --seed 42 --output /outputs/fox.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.76875** on C500 and **0.80625** on A100. With the shared CPU scorer, the same images score **0.76875** and **0.80000**, respectively. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model everyjourney_sdxl_0_9
```
