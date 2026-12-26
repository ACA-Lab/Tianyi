# SDXL IP Composition Adapter on MetaX C500

The [IP Composition Adapter](https://huggingface.co/ostris/ip-composition-adapter/tree/0d2ed55c441a20c20e09da4dc086097703f26b61)
uses a reference photo to guide the layout of an SDXL image. The prompt
describes what to draw.

## Inference

Build the [shared image](../README.md#setup) and set `MUXI_RENDER_DEVICE` to the assigned card. Copy the
[shared A100 lookup table](../pyramid_flow_sd3/README.md#inference) to
`outputs/a100-trig.npz` to reproduce the initial noise for each seed.
The first run downloads the adapter and
[CLIP-H](https://huggingface.co/h94/IP-Adapter/tree/018e402774aeeddd60609b4ecdb7e298259dc729/models/image_encoder)
from Hugging Face and [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
from ModelScope.

Example input · [bench.jpg](../../../models/ip_composition_adapter_sdxl/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ip_composition_adapter_sdxl/run.sh \
  --image /workspace/tianyi/models/ip_composition_adapter_sdxl/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/ip_composition_adapter_sdxl/bench.png
```

The [A100 settings](../../../models/ip_composition_adapter_sdxl/config.json)
use FP32, a device generator, 30 Euler steps, guidance 3 and adapter scale 1.
The output is 1152 × 768.

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) with the first 100 prompts
and their matched COCO references. The evaluator downloads the photos,
generates one image per prompt with seeds 42–141 and averages the single-object
and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ip_composition_adapter_sdxl
```

Results go to `outputs/ip_composition_adapter_sdxl/geneval100_muxic500/`.
Append `--score-only` to reuse those outputs.
