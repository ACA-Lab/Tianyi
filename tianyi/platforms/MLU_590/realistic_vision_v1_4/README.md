# Realistic Vision v1.4 on MLU590

Realistic Vision v1.4 is a text-to-image model based on Stable Diffusion 1.5. The shared MLU590 image downloads the pinned Diffusers components and bundled VAE from Hugging Face. Both platforms use FP16, 20 PNDM steps with guidance 7.5, and an empty negative prompt at 512 × 512. [Checkpoint and settings](../../../models/realistic_vision_v1_4/config.json)

```sh
bash tianyi/platforms/MLU_590/realistic_vision_v1_4/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_vision_v1_4/bench.png
```

On the 100-prompt GenEval subset, MLU590 scored **0.63125** and A100 scored **0.62500**. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model realistic_vision_v1_4
```
