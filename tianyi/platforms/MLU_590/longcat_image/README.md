# LongCat-Image on MLU590

LongCat-Image is a text-to-image model with a Qwen2.5-VL text encoder. The MLU590 runner uses prompt rewriting and 50 FlowMatch Euler steps to generate 1024 × 1024 images.

## Inference

The first run downloads the checkpoint from Hugging Face and saves the generated image at `outputs/sample.png`.

```sh
tianyi/platforms/MLU_590/longcat_image/run.sh \
  --prompt "a photograph of a red bicycle" --seed 42 --output /outputs/sample.png
```

## Evaluation

GenEval checks object counts and identities on 100 prompts. The report is `outputs/longcat_image/geneval100-mlu590/geneval_metrics.json`.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model longcat_image
```
