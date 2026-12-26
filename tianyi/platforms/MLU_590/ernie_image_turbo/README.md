# ERNIE-Image-Turbo on MLU590

[ERNIE-Image-Turbo](https://huggingface.co/baidu/ERNIE-Image-Turbo/tree/bc68c81e2a1730a394d5fc9fae70713dee940140) is Baidu's eight-step text-to-image model. The launcher downloads the pinned checkpoint from Hugging Face. The A100 and MLU590 entries use the native prompt enhancer, 848 × 1264 output, guidance 1.0 and BF16 model weights with an FP32 VAE decode.

## Inference

```sh
bash tianyi/platforms/MLU_590/ernie_image_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ernie_image_turbo
```

The archived 100-prompt GenEval scores were 0.91250 on MLU590 and 0.94375 on A100.
