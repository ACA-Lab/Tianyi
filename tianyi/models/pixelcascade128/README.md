# PixelCascade128 v0.1

The [PixelCascade LoRA](https://huggingface.co/nerijs/pixelcascade128-v0.1) patches the Stable Cascade Stage C prior and its CLIP encoder. The A100 recipe uses BF16 and CPU offload: the prior runs 20 steps at CFG 4, then the decoder runs 10 steps at CFG 0. The result is 512 × 512.

```sh
bash tianyi/models/pixelcascade128/run.sh --prompt 'pixel art, a cute corgi' --seed 42 --output /outputs/corgi.png
python3 evaluation/geneval/evaluate.py --model pixelcascade128
```

The [GenEval100 evaluation](../../../evaluation/geneval/) scored **0.4125**. It passes the benchmark prompts unchanged. The single-object and two-object accuracies were 0.625 and 0.20.
