# QwenImage Rebalance V1 on MLU590

[Rebalance V1](https://huggingface.co/lrzjason/QwenImage-Rebalance) generates images from text. The ComfyUI workflow pairs its FP8 transformer with the [Lightning V2 LoRA](https://huggingface.co/lightx2v/Qwen-Image-Lightning). The [A100 settings](../../../models/qwen_image_rebalance_v1/config.json) use eight Euler steps, the beta schedule and CFG 1.

## Inference

Run from the repository root. The first run downloads the weights from Hugging Face. This example writes an 896 × 1536 image to `outputs/sample.png`.

```bash
bash tianyi/platforms/MLU_590/qwen_image_rebalance_v1/run.sh \
  --prompt "a storefront with a sign reading BOOKS" --seed 42 --output /outputs/sample.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model qwen_image_rebalance_v1
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images and writes the category scores to `outputs/qwen_image_rebalance_v1/geneval100-mlu590/geneval_metrics.json`.
