# XLabs FLUX ControlNet Canny v2 on MetaX C500

[XLabs Canny v2](https://huggingface.co/XLabs-AI/flux-controlnet-collections)
guides FLUX.1-dev with edges from a reference photo. The runner extracts
edges at thresholds 100 and 200 and generates a 512 × 512 image in BF16.

## Inference

Follow the [C500 setup](../README.md#setup) on a host with AVX-512F,
AVX-512DQ and FMA. The CPU handles the control image and selected FLUX
projections. CLIP accumulates residuals in FP32.

Reuse the [A100 rounding tables](../ctm_lsun_bedroom/README.md#inference)
for noise and layer normalization. Place `a100-trig.npz` and `ctm/rsqrt.raw` under `outputs/`. The runner downloads FLUX.1-dev
from ModelScope and the Canny v2 weights from Hugging Face.

Example input · [bench.jpg](../../../models/xlabs_flux_controlnet_canny_v2/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/xlabs_flux_controlnet_canny_v2/run.sh \
  --image /workspace/tianyi/models/xlabs_flux_controlnet_canny_v2/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

The [shared settings](../../../models/xlabs_flux_controlnet_canny_v2/config.json)
use 12 steps, guidance 4, true guidance 3, control weight 0.8 and an empty
negative prompt.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) pairs the first 100 prompts
with COCO validation photos, uses seeds 42–141 and scores the outputs on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_controlnet_canny_v2
```
