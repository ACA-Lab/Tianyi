# XLabs FLUX ControlNet Canny on MLU590

[XLabs Canny](https://huggingface.co/XLabs-AI/flux-controlnet-canny/tree/0fafeb11d6f4f75e749275e6be44b6013c89b986) uses edges from a reference photo to guide FLUX.1-dev. The [A100 sampler](../../../models/xlabs_flux_controlnet_canny/config.json) runs 12 steps at 512 × 512 with guidance 4, true CFG 3 and control weight 0.8.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) for the initial noise. The launcher downloads ControlNet from Hugging Face and the [FLUX.1-dev components](../../../models/xlabs_controlnet/base.json) from ModelScope.

Example input · [bench.jpg](../../../models/xlabs_flux_controlnet_canny/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/xlabs_flux_controlnet_canny/run.sh \
  --image /workspace/tianyi/models/xlabs_flux_controlnet_canny/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/xlabs_flux_controlnet_canny/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and [93 COCO photos plus seven composites](../../../../evaluation/geneval/coco_val2014.jsonl). The CPU scorer counted 62/80 single-object and 9/20 two-object matches on both platforms, for a mean of **0.6125**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model xlabs_flux_controlnet_canny
```
