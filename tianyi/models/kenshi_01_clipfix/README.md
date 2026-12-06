# Kenshi 01

Converting `KENSHI01_Pruned.safetensors` reproduces the archived A100 GenEval weights for the text encoder, UNet and VAE. The single-image ComfyUI example used `ClipFix`. The GenEval launcher uses 512 × 512 images, 50 PNDM steps, guidance 7.5 and CPU-seeded noise. The text encoder and UNet run in FP16 and the bundled VAE decodes in FP32. [Checkpoint](https://huggingface.co/SweetLuna/Kenshi/blob/df91362aaa3307adb89e4dec81e1f05cad5646eb/KENSHI%2001/KENSHI01_Pruned.safetensors)

```bash
bash tianyi/models/kenshi_01_clipfix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/geneval/evaluate.py --model kenshi_01_clipfix
```

The archived 100-prompt evaluation passed 76/80 single-object and 11/20 two-object prompts. Mean category accuracy was **0.75**. [GenEval protocol](../../../evaluation/geneval/README.md)
