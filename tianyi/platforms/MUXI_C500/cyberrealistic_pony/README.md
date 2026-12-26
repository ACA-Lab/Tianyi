# CyberRealistic Pony on MetaX C500

[CyberRealistic Pony](https://huggingface.co/cyberdelia/CyberRealisticPony)
is an SDXL checkpoint for generating photographic images from text.
The [A100 loader](../../../models/stable_diffusion_xl.py) loads the V10.0
checkpoint and its built-in VAE in FP16.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
the checkpoint and [SDXL configuration](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/cyberrealistic_pony/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [sampling settings](config.json)
use 30 DPM++ 2M Karras steps and guidance 5. Each prompt uses a seeded
CPU generator to produce one 896 × 1152 image.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts and seeds 42–141. The overall score averages the single-object
and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cyberrealistic_pony
```
