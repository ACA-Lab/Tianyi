# HunyuanDiT v1.2

Generate an image on one NVIDIA A100 with Tencent's Diffusers release, its BERT and T5 text encoders, and its DDPM scheduler. The archived run loaded all four neural networks in FP16 and used a CUDA generator. It kept the pipeline's default resolution and guidance scale, producing 1024 × 1024 images at guidance scale 5 over 50 steps. [Model release](https://huggingface.co/Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers/tree/5e96094e0ad19e7f475de8711f03634ca0ccc40c) · [Generation settings](config.json)

```bash
bash tianyi/models/hunyuandit_v1_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hunyuandit_v1_2/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.9625**, with 78 of 80 single-object prompts and 19 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model hunyuandit_v1_2
```
