# Kenshi 01 ClipFix

The A100 run used `KENSHI 01/KENSHI01_ClipFix.safetensors` at 512 × 512, with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. The text encoder and U-Net ran in FP16 and the bundled VAE decoded in FP32. [Checkpoint](https://huggingface.co/SweetLuna/Kenshi/tree/df91362aaa3307adb89e4dec81e1f05cad5646eb)

```bash
bash tianyi/models/kenshi_01_clipfix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/geneval/evaluate.py --model kenshi_01_clipfix
```

The archived 100-prompt evaluation passed 76/80 single-object and 11/20 two-object prompts. Mean category accuracy was **0.75**. [GenEval protocol](../../../evaluation/geneval/README.md)
