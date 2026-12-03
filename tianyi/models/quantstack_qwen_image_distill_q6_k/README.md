# QuantStack Qwen-Image-Distill Q6_K

Generate 1024 × 1024 images with the publisher’s Q6_K GGUF denoiser. The A100 workflow used the scaled FP8 Qwen 2.5 VL 7B text encoder, the Qwen-Image VAE, Euler with the simple schedule, shift 3.1, 15 steps and CFG 1. The negative prompt was empty. [Checkpoint](https://huggingface.co/QuantStack/Qwen-Image-Distill-GGUF/tree/775cf6720f00e179754364952b1015ccc85c2927) · [Workflow](workflow.json)

```sh
bash tianyi/models/quantstack_qwen_image_distill_q6_k/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/quantstack_qwen_image_distill_q6_k/bench.png
```

GenEval accepted 79/80 single-object images and 20/20 two-object images. Mean category accuracy was **0.99375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model quantstack_qwen_image_distill_q6_k
```
