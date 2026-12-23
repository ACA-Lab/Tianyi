# i1-3B on MetaX C500

[Princeton i1-3B](https://huggingface.co/zlab-princeton/i1-3B) generates
1024 × 1024 images with a diffusion transformer, T5Gemma and the FLUX.2 VAE.
It uses the [A100 settings](../../../models/i1_3b/config.json) in BF16 with
250 steps, guidance 12, guidance rescale 1 and timestep shift 0.3.

## Inference

Run once on an A100 to capture the rounding of the noise and attention
operations. Copy `outputs/i1.npz` to the same location on the C500 host.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.i1_3b.capture
```

Follow the [C500 setup](../README.md#setup) and run from the repository root.
The first run downloads i1, [T5Gemma](https://huggingface.co/google/t5gemma-2b-2b-ul2-it)
and the [FLUX.2 VAE](https://huggingface.co/black-forest-labs/FLUX.2-dev)
from Hugging Face. Use an HF token with access to the gated files.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/i1_3b/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts without rewriting and seeds 42–141. Keep `TIANYI_ASSET_DIR` set.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model i1_3b
```
