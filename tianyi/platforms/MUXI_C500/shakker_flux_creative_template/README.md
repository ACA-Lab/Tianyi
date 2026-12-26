# Shakker FLUX One-Click Creative Template on MetaX C500

[One-Click Creative Template](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-One-Click-Creative-Template)
arranges four photos around a cartoon of the same subject. The launcher adds the
author's trigger sentence to the subject description. It fuses the adapter into
FLUX.1-dev at strength 1.0 in BF16 and uses 24 FlowMatch Euler steps with
guidance 3.5 at 960 × 1280.

## Inference

Run from the repository root with the [shared C500 image](../README.md#setup).
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the adapter from Hugging Face.

```bash
bash tianyi/platforms/MUXI_C500/shakker_flux_creative_template/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_creative_template/bench.png
```

## Evaluation

Generate one image for each of the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with CPU seeds 42 to 141. The CPU evaluator checks the objects in the original
prompts and averages the single-object and two-object accuracies.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_creative_template
```

Use this module in the Python 3.10 A100 image to apply the same trigger
sentence and 960 × 1280 sampling settings. See the [paired GenEval commands](../../../../evaluation/geneval/MUXI_C500.md#paired-shakker-flux-runs-on-a100).
