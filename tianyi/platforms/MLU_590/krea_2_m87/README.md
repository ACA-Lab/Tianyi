# Krea 2 Turbo with M87 on MLU590

[M87](https://huggingface.co/mgwr/M87) is a LoRA for [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo). Set `HF_TOKEN` with access to the Turbo checkpoint. The launcher downloads the base model, adapter and VAE from Hugging Face and the [Qwen3-VL encoder](https://modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct) from ModelScope.

## Inference

The [pipeline](../../../models/krea_2_m87/infer.py) applies M87 at strength 0.8. It adds `--preview, ` to your prompt and generates a 1024 × 1024 image in eight BF16 steps with CFG 1 and scheduler shift 1.15.

```bash
bash tianyi/platforms/MLU_590/krea_2_m87/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_m87/bench.png
```

## [GenEval](../../../../evaluation/geneval/README.md)

With the first 100 prompts and seeds 42–141, M87 scored **0.96250** on MLU590 and **0.96875** on A100. The MLU590 detector reproduced all 100 original decisions.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model krea_2_m87
```
