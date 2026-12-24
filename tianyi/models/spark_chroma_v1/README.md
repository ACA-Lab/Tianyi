# SPARK Chroma V1 on A100

[SPARK Chroma V1](https://huggingface.co/SG161222/SPARK.Chroma_v1) generates images from text in ComfyUI. The launcher downloads the checkpoint, T5 encoder and VAE from Hugging Face.

## Inference

The [workflow](workflow.json) uses DPM++ 2M with the simple schedule over 40 steps at 1152 × 896 and CFG 4.

```bash
bash tianyi/models/spark_chroma_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## GenEval

Use all 553 prompts and seeds 42–594. GenEval averages the six category scores.

```bash
python3 evaluation/geneval/evaluate.py --model spark_chroma_v1 --full
```
