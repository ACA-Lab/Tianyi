# CyberRealistic V6

The A100 run used `CyberRealistic_V6.0_FP16.safetensors` at 512 × 512, with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. The external CLIP text encoder, U-Net and bundled VAE ran in FP16. [Checkpoint](https://huggingface.co/cyberdelia/CyberRealistic/tree/99827f96edd717dacb28c68560680c201c55df05)

```bash
bash tianyi/models/cyberrealistic_v6/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/geneval/evaluate.py --model cyberrealistic_v6
```

The archived 100-prompt evaluation passed 80/80 single-object and 14/20 two-object prompts. Mean category accuracy was **0.85**. [GenEval protocol](../../../evaluation/geneval/README.md)
