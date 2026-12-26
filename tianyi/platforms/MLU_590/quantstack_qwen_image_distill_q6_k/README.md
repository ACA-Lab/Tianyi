# Qwen-Image-Distill Q6_K on MLU590

QuantStack's Q6_K checkpoint is a GGUF conversion of the distilled Qwen-Image model. It uses a Qwen2.5-VL text encoder and the Qwen-Image VAE. The shared MLU590 image runs the A100 ComfyUI graph at 1024 × 1024 with 15 Euler steps and CFG 1.0. The checkpoint, encoder and VAE are downloaded from Hugging Face on first use. [GGUF weights](https://huggingface.co/QuantStack/Qwen-Image-Distill-GGUF/tree/775cf6720f00e179754364952b1015ccc85c2927) · [Encoder and VAE](https://huggingface.co/Comfy-Org/Qwen-Image/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc/split_files)

## Inference

Run from the repository root. The default output mount writes the image to `outputs/quantstack_qwen_image_distill_q6_k/sample.png`.

```sh
bash tianyi/platforms/MLU_590/quantstack_qwen_image_distill_q6_k/run.sh \
  --prompt 'a photo of a blue bicycle against a yellow brick wall' \
  --seed 42 --output /outputs/quantstack_qwen_image_distill_q6_k/sample.png
```

## Evaluation

GenEval scores 100 published prompts using seeds 42 through 141. The same Docker image runs inference on MLU590 and scoring on CPU. The archived MLU590 run scored **0.99375**, with 79/80 single-object and 20/20 two-object prompts correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model quantstack_qwen_image_distill_q6_k
```

The generated images and `geneval_metrics.json` are saved under `outputs/quantstack_qwen_image_distill_q6_k/geneval100-mlu590/`.
