# FLUX.1-dev SRPO on MetaX C500

[FLUX.1-dev SRPO](https://huggingface.co/rockerBOO/flux.1-dev-SRPO/tree/7adc0b0d6cc5e11df02f18cb9f64e6fdd07e3bd8)
replaces the FLUX.1-dev transformer with one trained using Semantic Relative
Preference Optimization. The transformer, text encoders and VAE run in BF16
on one C500.

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository root.
The first run downloads the SRPO transformer from Hugging Face and the other
[FLUX.1-dev components](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope.

```sh
bash tianyi/platforms/MUXI_C500/rockerboo_flux_srpo/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [configuration](config.json) uses 28 steps, guidance 3.5 and a CPU
generator for 1024 × 1024 images.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) pairs the first 100
prompts with seeds 42–141. The score averages the single-object and
two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model rockerboo_flux_srpo
```
