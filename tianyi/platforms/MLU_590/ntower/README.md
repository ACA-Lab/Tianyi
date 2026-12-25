# Namsan Tower for FLUX on MLU590

This LoRA depicts N Seoul Tower and its surroundings on Namsan. The
launcher adds `namsan tower` at the end of each prompt and uses strength 1.0.

## Inference

From the repository root, use the [MLU590 image](../../../../dockerfiles/README.md).
The first run fetches [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [LoRA](https://huggingface.co/seawolf2357/ntower/tree/286feaf49a72bb784f3c5889aa56439aff248474)
from Hugging Face. Inference uses BF16 at 512 × 512 with 20 FlowMatch Euler steps
and guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/ntower/run.sh \
    --prompt 'a night view of Seoul from a wooded hillside' --seed 42 --output /outputs/ntower.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts.
Both platforms draw initial noise on the CPU with seeds 42–141.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model ntower
```
