# Animation2K for FLUX on MLU590

Animation2K gives FLUX.1-dev images the look of early 2000s animation.
Use a plain description without a trigger word. The adapter strength is 1.2.

## Inference

From the repository root, use the [MLU590 image](../../../../dockerfiles/README.md).
The first run fetches [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [LoRA](https://huggingface.co/nerijs/animation2k-flux/tree/f6e499a1b99a962979e043a26b086640d0961189)
from Hugging Face. Inference uses BF16 at 1024 × 1024 with 28 FlowMatch Euler steps
and guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/nerijs_flux_animation2k/run.sh \
    --prompt 'a commuter train crossing a river at sunset' --seed 42 --output /outputs/nerijs_flux_animation2k.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts.
Both platforms draw initial noise on the CPU with seeds 42–141.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model nerijs_flux_animation2k
```
