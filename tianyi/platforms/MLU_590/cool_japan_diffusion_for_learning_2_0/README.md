# Cool Japan Diffusion for Learning 2.0 on MLU590

Cool Japan Diffusion is AI Picasso's text-to-image model for Japanese illustrations. It uses the same FP16 checkpoint, 512×512 resolution, 50 DDIM steps, guidance scale 7.5 and CPU random generator as the A100 example. The MLU adapter preserves the FP16 GroupNorm rounding used by the validated run. [Checkpoint](https://huggingface.co/aipicasso/cool-japan-diffusion-for-learning-2-0/tree/5435f9990f8c9cbcd8bc251d58a7677897abf69d)

```bash
bash tianyi/platforms/MLU_590/cool_japan_diffusion_for_learning_2_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cool_japan_diffusion_for_learning_2_0/bench.png
```

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model cool_japan_diffusion_for_learning_2_0
```

GenEval scores the original 100-prompt subset using the shared CPU judge. [Evaluation protocol](../../../../evaluation/geneval/README.md)
