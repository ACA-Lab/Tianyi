# FantasyMix on MLU590

FantasyMix is a Stable Diffusion model for text-to-image generation. The shared MLU590 image downloads the pinned Diffusers checkpoint and its bundled VAE from Hugging Face. Both platforms use FP16, a CPU generator and 50 PNDM steps with guidance 7.5 for 512 × 512 images. [Checkpoint and settings](../../../models/fantasy_mix/config.json)

```sh
bash tianyi/platforms/MLU_590/fantasy_mix/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/fantasy_mix/bench.png
```

Both platforms scored **0.675** on the 100-prompt GenEval subset. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model fantasy_mix
```
