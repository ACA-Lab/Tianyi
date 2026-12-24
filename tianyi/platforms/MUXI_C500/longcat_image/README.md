# LongCat-Image on MetaX C500

[LongCat-Image](https://huggingface.co/meituan-longcat/LongCat-Image)
uses a Qwen2.5-VL encoder to rewrite the prompt before generating an image.
The text encoder, diffusion transformer and VAE stay on one C500 in BF16.

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository root.
The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/longcat_image/run.sh \
  --prompt 'a wooden bench under a cherry tree' --seed 42 --output /outputs/bench.png
```

Sampling uses 50 flow-matching Euler steps at 1344 × 768, guidance 4
and CFG renormalization.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100
prompts with CPU seeds 42–141. The detector scores each image against
the original prompt.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model longcat_image
```
