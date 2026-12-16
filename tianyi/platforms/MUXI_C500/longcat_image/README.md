# LongCat-Image on MetaX C500

[LongCat-Image](https://huggingface.co/meituan-longcat/LongCat-Image) generates
images from text with a Qwen2.5-VL encoder and a diffusion transformer.
C500 uses the [A100 settings](../../../models/longcat_image/config.json) for
1344 × 768 images, 50 Euler steps, guidance 4 and CFG renormalization.
Both platforms use BF16, model CPU offload and a CPU random generator.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your render node. The first run downloads the
model from Hugging Face and writes the image to `outputs/bench.png`.

```sh
bash tianyi/platforms/MUXI_C500/longcat_image/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Both platforms disable prompt rewriting to keep the [GenEval](../../../../evaluation/geneval/README.md)
inputs unchanged. On the first 100 prompts, C500 scored 0.96875 and A100
scored 0.95000.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model longcat_image
```
