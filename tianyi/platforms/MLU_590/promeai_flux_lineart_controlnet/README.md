# PromeAI FLUX Lineart ControlNet on MLU590

[PromeAI Lineart ControlNet](https://huggingface.co/promeai/FLUX.1-controlnet-lineart-promeai) guides FLUX.1-dev with white outlines on a black background. The launcher downloads the pinned ControlNet from Hugging Face and base weights from ModelScope.

## Inference

Example input · [lineart.png](../../../models/promeai_flux_lineart_controlnet/lineart.png)

```bash
bash tianyi/platforms/MLU_590/promeai_flux_lineart_controlnet/run.sh \
  --image /workspace/tianyi/models/promeai_flux_lineart_controlnet/lineart.png \
  --prompt 'A wooden bench in a park' \
  --seed 42 --output /outputs/bench.png
```

The sampler keeps the condition dimensions and uses BF16, 28 steps, guidance 3.5 and ControlNet scale 0.6.

## Evaluation

Prepare the 100 condition maps on A100 once. This step downloads the public COCO photos and PiDiNet weights.

```bash
python3 evaluation/coco_pidinet_lineart/evaluate.py --prepare-only
```

Copy the resulting `conditions/` directory to `outputs/promeai_flux_lineart_controlnet/coco_pidinet100/` on the MLU host.

```bash
python3 evaluation/coco_pidinet_lineart/evaluate_MLU590.py --model promeai_flux_lineart_controlnet
```

The evaluator verifies the condition pixels, generates the images on MLU590 and writes the 8-pixel edge F1 to `metrics.json` in the output directory.
