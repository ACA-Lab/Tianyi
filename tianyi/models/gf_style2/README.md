# Gf_style2

The A100 run used `Gf_style2.ckpt` at 512 × 512, with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. The text encoder and U-Net ran in FP16 and the bundled VAE decoded in FP32. [Checkpoint](https://huggingface.co/xiaolxl/Gf_style2/tree/0ba97a9f34fd7eac063e6075dd7579fbf7a19620)

```bash
bash tianyi/models/gf_style2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/geneval/evaluate.py --model gf_style2
```

The archived 100-prompt evaluation passed 77/80 single-object and 11/20 two-object prompts. Mean category accuracy was **0.75625**. [GenEval protocol](../../../evaluation/geneval/README.md)
