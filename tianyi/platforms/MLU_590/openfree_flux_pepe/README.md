# Pepe for FLUX on MLU590

This LoRA adds the Pepe frog character to FLUX.1-dev. Describe the scene
and the launcher adds the trigger word `pepe`. The adapter strength is 1.0.

## Inference

From the repository root, use the [MLU590 image](../../../../dockerfiles/README.md).
The first run fetches [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [LoRA](https://huggingface.co/openfree/pepe/tree/1fd59fefe05048d3ab24f18391683e27a0e53590)
from Hugging Face. Inference uses BF16 at 1024 × 1024 with 28 FlowMatch Euler steps
and guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/openfree_flux_pepe/run.sh \
    --prompt 'a frog holding a small umbrella in the rain' --seed 42 --output /outputs/openfree_flux_pepe.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts.
Both platforms draw initial noise on the CPU with seeds 42–141.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_pepe
```
