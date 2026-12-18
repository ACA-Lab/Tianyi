# DALL·E Mega on MLU590

[DALL·E Mega](https://huggingface.co/dalle-mini/dalle-mega/tree/be8f4b3c6fd45793a2d6a61caa85b5cc051f1c07) predicts 256 image tokens from a text prompt. The [VQGAN decoder](https://huggingface.co/dalle-mini/vqgan_imagenet_f16_16384/tree/9f990ec03ea054204706013e2176bbb498ebc387) turns them into a 256 × 256 RGB image.

## Inference

Run from the repository root. The first run downloads the original Flax weights and tokenizer from Hugging Face. BART runs both guidance passes on MLU590 with FP16 projections and FP32 layer normalization. JAX samples the next token on CPU using the [shared guidance scale](../../../models/dalle_mega/config.json) of 10 and the checkpoint’s top 50 logits. VQGAN decodes on MLU590 in FP32.

```sh
bash tianyi/platforms/MLU_590/dalle_mega/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/dalle_mega/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dalle_mega
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141 and scores them on CPU. MLU590 passed 76 of 80 single-object prompts and 7 of 20 two-object prompts, for **0.65000** overall. A100 scored **0.65625**.
