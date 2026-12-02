# Anything v4.5

The A100 evaluation uses the author's Diffusers checkpoint with float16 weights and its PNDM scheduler. Each 512 × 512 image is generated in 50 denoising steps with guidance scale 7.5 and a seeded CPU random generator. [Published model](https://huggingface.co/ckpt/anything-v4.5/tree/68d1da2982aa16fd052a5d43be13e08c0efc32b5) · [Configuration](config.json)

Generate one image from the repository root.

```bash
bash tianyi/models/anything_v4_5/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/anything_v4_5/sample.png
```

Run the complete 100-image evaluation.

```bash
python3 evaluation/geneval/evaluate.py --model anything_v4_5
```

The archived GenEval score is **0.74375**. The evaluator accepted 75 of 80 single-object prompts and 11 of 20 two-object prompts. The score is the mean of those two category accuracies. [Evaluation script](../../../evaluation/geneval/evaluate.py)

The weight archive also records [ModelScope revision `16ae8a26`](https://modelscope.cn/models/ckpt/anything-v4.5/files?Revision=16ae8a26d9636bc6bec613b8324612301be7784b). The pinned Hugging Face revision in the evaluation contract supplies the same checkpoint components and configuration files.
