# Realistic Vision V5.1 noVAE on MLU590

Realistic Vision V5.1 noVAE is a text-to-image model based on Stable Diffusion 1.5. The shared MLU590 image downloads the pinned Diffusers snapshot, including its VAE, from Hugging Face. Both platforms use FP16, 30 Euler Ancestral steps, guidance 5 and the same fixed negative prompt at 512 × 512. [Checkpoint and settings](../../../models/realistic_vision_v5_1_novae/config.json)

```sh
bash tianyi/platforms/MLU_590/realistic_vision_v5_1_novae/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v5_1_novae/bench.png
```

On the 100-prompt GenEval subset, MLU590 scored **0.73750** and A100 scored **0.75000**. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model realistic_vision_v5_1_novae
```
