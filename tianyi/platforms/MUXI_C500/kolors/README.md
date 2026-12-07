# Kolors on MetaX C500

Kolors is a text-to-image model that can follow prompts in Chinese and English. C500 and A100 load the same checkpoint in FP16 with model CPU offload. Both generate 512 × 512 images with 25 Euler steps, guidance 5.0, an empty negative prompt, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned checkpoint on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Model weights](https://huggingface.co/Kwai-Kolors/Kolors/tree/59e638b67119d3b8e74c3f4905c6572deb4dbfbc)

```sh
bash tianyi/platforms/MUXI_C500/kolors/run.sh \
  --prompt '清晨竹林里的一座小木屋' --seed 42 --output /outputs/cabin.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.66875** on C500 and **0.65000** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kolors
```
