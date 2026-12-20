# DALL·E Mini on MLU590

[DALL·E Mini](https://huggingface.co/dalle-mini/dalle-mini/tree/b379105618f722c8b215efb98c6b0b58e2cf9ea2) predicts 256 image tokens from a prompt. The [VQGAN decoder](https://huggingface.co/dalle-mini/vqgan_imagenet_f16_16384/tree/9f990ec03ea054204706013e2176bbb498ebc387) turns them into a 256 × 256 RGB image.

## Inference

Run from the repository root. The first run downloads the tokenizer and both Flax checkpoints from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/dalle_mini/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/dalle_mini/bench.png
```

DalleBart and VQGAN run on MLU590. Mini starts with token 16384 and uses the [A100 guidance scale](../../../models/dalle_mini/config.json) of 10. JAX samples each token on CPU from all 16,385 logits.

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model dalle_mini
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141. The CPU evaluator scores 80 single-object images and 20 two-object images, then averages the two accuracy rates.
