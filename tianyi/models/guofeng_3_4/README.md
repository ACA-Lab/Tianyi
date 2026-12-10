# GuoFeng 3.4

The runner loads `GuoFeng3.4.safetensors` and generates 1024 × 1024 images with 50 DDIM steps, guidance 5 and CPU-seeded noise. The text encoder and U-Net run in FP16, and the bundled VAE decodes in FP32. [Checkpoint and author settings](https://huggingface.co/xiaolxl/GuoFeng3/tree/9d5b9ff2e31660ec58bfb552468aca42faabe12d)

```bash
bash tianyi/models/guofeng_3_4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/geneval/evaluate.py --model guofeng_3_4
```

The 100-prompt retest scored **0.64375** with these settings. The earlier 512 × 512 PNDM run scored **0.74375**. [GenEval protocol](../../../evaluation/geneval/README.md)
