# Clarity v3

The A100 run used `Clarity_v3.safetensors` at 512 × 512, with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. The text encoder and U-Net ran in FP16 and the bundled VAE decoded in FP32. [Checkpoint](https://huggingface.co/nDimensional/Clarity/tree/1c005d5ae78d672074765f3ed5a69fa3cc42821d)

```bash
bash tianyi/models/clarity_v3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/geneval/evaluate.py --model clarity_v3
```

The archived 100-prompt evaluation passed 80/80 single-object and 11/20 two-object prompts. Mean category accuracy was **0.775**. [GenEval protocol](../../../evaluation/geneval/README.md)
