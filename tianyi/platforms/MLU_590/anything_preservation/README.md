# Anything-Preservation on MLU590

Anything-Preservation is a Stable Diffusion model for anime-style illustrations. It uses the same FP16 checkpoint, 512×640 resolution, 50 DPM-Solver steps, guidance scale 12 and negative prompt as the A100 example. Both platforms use their device's random generator with the same seeds. [Checkpoint](https://huggingface.co/AdamOswald1/Anything-Preservation/tree/cfdfefe3a6f357c1a47b5e9c49d551ea1fc49596)

```bash
bash tianyi/platforms/MLU_590/anything_preservation/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/anything_preservation/bench.png
```

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model anything_preservation
```

The GenEval command uses the archived 100-prompt subset and the shared CPU judge. [Evaluation protocol](../../../../evaluation/geneval/README.md)
