# Animation2K for FLUX

Animation2K gives FLUX.1-dev images the look of early 2000s animation.
Use a plain description without a trigger word. The adapter strength is 1.2.

## Inference

The launcher fetches FLUX.1-dev from ModelScope and the [LoRA](https://huggingface.co/nerijs/animation2k-flux/tree/f6e499a1b99a962979e043a26b086640d0961189)
from Hugging Face. It generates a 1024 × 1024 image in BF16 with 28 steps,
guidance 3.5 and a maximum text length of 512 tokens.

```bash
bash tianyi/models/nerijs_flux_animation2k/run.sh \
    --prompt 'a commuter train crossing a river at sunset' --seed 42 --output /outputs/nerijs_flux_animation2k.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) uses the first 100 prompts and seeds
42–141. The CPU generator supplies the initial noise for both platforms.

```bash
python3 evaluation/geneval/evaluate.py --model nerijs_flux_animation2k
```
