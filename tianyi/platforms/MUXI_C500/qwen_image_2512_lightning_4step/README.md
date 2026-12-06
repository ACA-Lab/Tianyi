# Qwen-Image-2512 Lightning on MetaX C500

Qwen-Image-2512 Lightning generates images from text in four denoising steps. The C500 launcher uses the A100 inference entry point and configuration. It runs the base checkpoint and Lightning adapter in BF16, generates one 1328 × 1328 image per prompt, and seeds the random generator on the CPU. The first run downloads the pinned [base checkpoint](https://modelscope.cn/models/Qwen/Qwen-Image-2512) and [Lightning adapter](https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning/tree/a52649c9d0f6e1a248bff13f0df33bb8a2abdb52).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/qwen_image_2512_lightning_4step/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image_2512_lightning_4step
```

[GenEval100](../../../../evaluation/geneval/README.md) uses the same 100 prompts and seeds 42–141 as the A100 evaluation. The accepted C500 run scored **1.000**.
