# Shakker FLUX Vector Journey on MetaX C500

[Vector Journey](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Vector-Journey)
draws illustrated subjects against realistic backgrounds. The [prompt function](../../../models/shakker_flux_vector_journey/infer.py)
appends `artistic style blends reality and illustration elements.` to the
description. The launcher fuses the adapter into FLUX.1-dev at strength 1.0
in BF16 and uses 24 FlowMatch Euler steps with guidance 3.5 at 768 × 1024.

## Inference

Run from the repository root with the [shared C500 image](../README.md#setup).
The launcher downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the adapter from Hugging Face.

```bash
bash tianyi/platforms/MUXI_C500/shakker_flux_vector_journey/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_vector_journey/bench.png
```

## Evaluation

Generate one image for each of the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with CPU seeds 42 to 141.
GenEval checks the objects in the original prompts on CPU and averages
the single-object and two-object accuracies.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_vector_journey
```

For the paired run, use this module in the Python 3.10 A100 image so
both platforms apply the same trigger phrase and LoRA strength. See the [paired GenEval commands](../../../../evaluation/geneval/MUXI_C500.md#paired-shakker-flux-runs-on-a100).
