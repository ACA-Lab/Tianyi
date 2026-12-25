# Shou Xin on MLU590

Shou Xin is a pencil sketch LoRA for FLUX.1-dev. The launcher adds
`shou_xin, pencil sketch, ` before the prompt and uses strength 1.0.
Accept the adapter terms and run `hf auth login` on the host before use.

## Inference

From the repository root, use the [MLU590 image](../../../../dockerfiles/README.md).
The first run fetches [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [LoRA](https://huggingface.co/Datou1111/shou_xin/tree/5b6bd7c1f0f3dc4beb60cacf2068c4cdb7ed6310)
from Hugging Face. Inference uses BF16 at 512 × 512 with 20 FlowMatch Euler steps
and guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/shou_xin/run.sh \
    --prompt 'a sparrow perched on a branch' --seed 42 --output /outputs/shou_xin.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts.
Both platforms draw initial noise on the CPU with seeds 42–141.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model shou_xin
```
