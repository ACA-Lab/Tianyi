# Qwen-Image-2512 on MetaX C500

Qwen-Image-2512 generates images from text. This launcher uses the original BF16 checkpoint, sequential CPU offload on one C500 and 50 sampling steps at 1664 × 928. The model is downloaded from a fixed Hugging Face revision. [Checkpoint](https://huggingface.co/Qwen/Qwen-Image-2512/tree/25468b98e3276ca6700de15c6628e51b7de54a26)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/qwen_image_2512/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image_2512
```

The [GenEval100 benchmark](../../../../evaluation/geneval/README.md) checks 80 single-object and 20 two-object prompts. The accepted C500 run scored **0.89375**.
