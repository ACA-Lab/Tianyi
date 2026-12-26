# Cozy Book 800 on MetaX C500

Cozy Book 800 is a FLUX.1-dev LoRA for storybook illustrations. C500 uses the same BF16 base and LoRA as A100, with CPU offload, 512 × 512 output, 20 FlowMatch Euler steps, guidance 3.5, and a seeded CUDA generator. [Published LoRA](https://huggingface.co/fffiloni/cozy-book-800/tree/be4fb6f9f9c1b8c8e0a933c94aaddad803a735de)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned LoRA from Hugging Face and the FLUX.1-dev base from ModelScope. [C500 setup](../whitebox_cartoonizer/README.md) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

```sh
bash tianyi/platforms/MUXI_C500/cozy_book_800/run.sh \
  --prompt 'a storybook illustration of a fox reading by a fireplace' \
  --seed 42 --output /outputs/storybook.png
```

## Evaluation

On the same 100 GenEval prompts, the mean category accuracy was **0.7250** on C500 and **0.70625** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cozy_book_800
```
