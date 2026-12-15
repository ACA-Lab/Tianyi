# CyberRealistic Pony on MetaX C500

[CyberRealistic Pony](https://huggingface.co/cyberdelia/CyberRealisticPony)
is an SDXL checkpoint for generating photographic images from text.
The [A100 loader](../../../models/stable_diffusion_xl.py) loads the V10.0
checkpoint into FP32 for inference on both platforms.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
the checkpoint and [SDXL configuration](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/cyberrealistic_pony/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [sampling settings](../../../models/cyberrealistic_pony/config.json)
use 25 Euler ancestral steps, guidance 7 and an empty negative prompt.
The device generator produces one 1024 × 1024 image per prompt.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts and seeds 42–141. The overall score averages the single-object
and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cyberrealistic_pony
```
