# HunyuanDiT v1.2 on MLU590

[HunyuanDiT v1.2](https://huggingface.co/Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers) is Tencent’s text-to-image model for Chinese and English prompts. Both platforms use the same [checkpoint and sampling settings](../../../models/hunyuandit_v1_2/config.json). BERT, T5, the diffusion transformer and the VAE run in FP16. The pipeline generates a 1024 × 1024 image in 50 DDPM steps with guidance scale 5.

## Inference

Run from the repository root. The first run downloads the model from Hugging Face. To reproduce the A100 noise at initialization and each DDPM step, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

```bash
bash tianyi/platforms/MLU_590/hunyuandit_v1_2/run.sh \
    --prompt 'a photo of a bench' --seed 42 \
    --output /outputs/hunyuandit_v1_2/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.96250** on MLU590 and **0.96250** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model hunyuandit_v1_2
```
