# Anything v4.0

The A100 run used `anything-v4.0-pruned.safetensors` at 512 × 512, with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. The text encoder and U-Net ran in FP16 and the bundled VAE decoded in FP32. [Checkpoint](https://huggingface.co/xyn-ai/anything-v4.0/tree/2762eec42d63d5c7bc54d57cf30b631319729231)

```bash
bash tianyi/models/anything_v4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/geneval/evaluate.py --model anything_v4
```

The archived 100-prompt evaluation passed 75/80 single-object and 8/20 two-object prompts. Mean category accuracy was **0.66875**. [GenEval protocol](../../../evaluation/geneval/README.md)
