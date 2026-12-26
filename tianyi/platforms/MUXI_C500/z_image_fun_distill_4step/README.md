# Z-Image Fun Distill 4-Step 2603 on MetaX C500

The Fun Distill LoRA generates text-to-image results in four steps with the original Z-Image base. C500 uses the same BF16 checkpoints, adapter strength 0.8, 512 × 512 resolution, guidance 1, and CPU generator as A100. The C500 adaptation computes Transformer attention in FP32 and returns BF16. [Z-Image base](https://huggingface.co/Tongyi-MAI/Z-Image/tree/04cc4abb7c5069926f75c9bfde9ef43d49423021) · [Fun Distill LoRA](https://huggingface.co/alibaba-pai/Z-Image-Fun-Lora-Distill/tree/f9a4db417ab7d8c1c5ffa9c0f03bdd72ae4a070c)

## Inference

From the repository root, build the shared C500 image and set `MUXI_RENDER_DEVICE` for the allocated card. The runner downloads the base and LoRA to the Hugging Face cache. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/z_image_fun_distill_4step/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

GenEval uses the same 100 prompts and seeds on both platforms. The archived mean category accuracy was **0.89375** on C500 and **0.8875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_fun_distill_4step
```
