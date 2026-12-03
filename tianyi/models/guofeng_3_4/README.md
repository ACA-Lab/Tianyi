# GuoFeng 3.4

The A100 run used `GuoFeng3.4.safetensors` at 512 × 512, with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. The text encoder and U-Net ran in FP16 and the bundled VAE decoded in FP32. [Checkpoint](https://huggingface.co/xiaolxl/GuoFeng3/tree/9d5b9ff2e31660ec58bfb552468aca42faabe12d)

```bash
bash tianyi/models/guofeng_3_4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/geneval/evaluate.py --model guofeng_3_4
```

The archived 100-prompt evaluation passed 79/80 single-object and 10/20 two-object prompts. Mean category accuracy was **0.74375**. [GenEval protocol](../../../evaluation/geneval/README.md)
