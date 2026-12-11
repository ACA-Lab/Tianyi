# Realistic Vision V4.0 noVAE on MLU590

Realistic Vision V4.0 noVAE is a photorealistic Stable Diffusion 1.5 model. Inference uses the VAE bundled in the pinned Hugging Face Diffusers snapshot. Both platforms run in FP16 with 512 × 512 output, 30 Euler Ancestral steps, guidance 5 and the same fixed negative prompt. [Weights and sampling settings](../../../models/realistic_vision_v4_0_novae/config.json)

## Inference

```sh
bash tianyi/platforms/MLU_590/realistic_vision_v4_0_novae/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model realistic_vision_v4_0_novae
```

On the 100-prompt GenEval subset, MLU590 scored 0.71875 and A100 scored 0.74375.
