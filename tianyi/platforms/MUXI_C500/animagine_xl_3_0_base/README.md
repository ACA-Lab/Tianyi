# Animagine XL 3.0 Base on MetaX C500

Animagine XL 3.0 Base is an SDXL checkpoint for anime-style images.
The [A100 settings](../../../models/animagine_xl_3_0_base/config.json)
use FP16, a device generator and 20 Euler ancestral steps at 768 × 768
with guidance 7 and a fixed negative prompt.

## Inference

[Build the shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run
downloads the [Base checkpoint](https://huggingface.co/cagliostrolab/animagine-xl-3.0-base/tree/ea805598f9b809f2f094299ac9b648ac24f36785)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/animagine_xl_3_0_base/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/animagine_xl_3_0_base/bench.png
```

## Evaluation

Generate one image for each of the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141. The CPU evaluator reports mean accuracy across the
single-object and two-object categories.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model animagine_xl_3_0_base
```
