# Cornflower v7 on MLU590

Cornflower v7 is a Stable Diffusion 1.5 checkpoint for illustrations.
The pipeline loads the author's six textual inversions and applies the
Phantom hypernetwork to the U-Net's key and value projections.

## Inference

Run from the repository root. The first run downloads the
[checkpoint and add-ons](https://huggingface.co/Toooajk/Cornflower_v7/tree/19b16123e55ddac20562e551f355a72926c189e6)
and [CLIP encoder](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c/text_encoder)
from Hugging Face. The [A100 configuration](../../../models/cornflower_v7/config.json)
sets 640 × 960, 20 DPM2 ancestral steps with Karras sigmas, guidance 7
and CLIP skip 2.

```bash
bash tianyi/platforms/MLU_590/cornflower_v7/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/cornflower_v7/bench.png
```

The CPU computes the schedule and approximates the two CUDA Philox
streams. The first draw uses the requested seed. Ancestral draws use
the seed plus 31,337. CLIP, the U-Net and VAE run on one MLU590.

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model cornflower_v7
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The CPU scorer counted 64/80 single-object and 7/20
two-object matches on MLU590. Mean accuracy was **0.5750** on MLU590
and **0.5875** on A100.
