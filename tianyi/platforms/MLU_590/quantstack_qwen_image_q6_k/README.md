# Qwen-Image Q6_K on MLU590

This GGUF checkpoint is QuantStack's Q6_K conversion of Qwen-Image, a text-to-image model that supports both Chinese and English prompts. The shared MLU590 image loads the published checkpoint, Qwen2.5-VL encoder and VAE from Hugging Face. The A100 ComfyUI graph runs 50 Euler steps with CFG 4.0 at 1024 × 1024. [GGUF weights](https://huggingface.co/QuantStack/Qwen-Image-GGUF/tree/257f261fa92593bed760aa6fa3f7921a49fea00f) · [Encoder and VAE](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc/split_files)

## Inference

Run from the repository root. The default output mount writes the image to `outputs/quantstack_qwen_image_q6_k/sample.png`.

```sh
bash tianyi/platforms/MLU_590/quantstack_qwen_image_q6_k/run.sh \
  --prompt 'a photo of a white cup beside an open book on a wooden table' \
  --seed 42 --output /outputs/quantstack_qwen_image_q6_k/sample.png
```

## Evaluation

GenEval scores 100 published prompts with seeds 42 through 141. The same Docker image runs inference on MLU590 and scoring on CPU. The archived MLU590 run scored **0.99375**, with 79/80 single-object and 20/20 two-object prompts correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model quantstack_qwen_image_q6_k
```

The generated images and `geneval_metrics.json` are saved under `outputs/quantstack_qwen_image_q6_k/geneval100-mlu590/`.
