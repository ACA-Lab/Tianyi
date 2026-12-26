# Tempest v0.1 on MLU590

Tempest v0.1 is an SDXL checkpoint for text-to-image generation. The shared MLU590 image downloads the pinned Diffusers components from Hugging Face. Both platforms use FP16, a CPU generator and 50 Euler steps with guidance 7.5 for 512 × 512 images. [Checkpoint and settings](../../../models/tempest_v0_1/config.json)

```sh
bash tianyi/platforms/MLU_590/tempest_v0_1/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/tempest_v0_1/bench.png
```

On the 100-prompt GenEval subset, MLU590 scored **0.84375** and A100 scored **0.83750**. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model tempest_v0_1
```
