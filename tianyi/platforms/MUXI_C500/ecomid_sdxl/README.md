# SDXL EcomID on MetaX C500

[SDXL EcomID](https://huggingface.co/alimama-creative/SDXL-EcomID) generates portraits from text and a face reference. The [A100 workflow](../../../models/ecomid_sdxl/workflow.json) uses the fidelity preset, InstantID weight 0.3 and ControlNet strength 0.8. The C500 runs the UNet and text encoders in FP16 and decodes in FP32. Face analysis, EVA and PuLID projections run on the CPU.

## Inference

Use the shared C500 image and select an allocated render node. The first run downloads the [model weights](../../../models/ecomid_sdxl/config.json) and the author's [reference photo](https://huggingface.co/alimama-creative/SDXL-EcomID/blob/53d3ef774c6482e73736d755cbcac13e502c8c53/images/show_case/21.png). See the [InsightFace license](https://github.com/deepinsight/insightface#license) for face model usage terms.

```sh
bash tianyi/platforms/MUXI_C500/ecomid_sdxl/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/ecomid_sdxl/bench.png
```

The sampler uses the same Euler schedule as A100, with 50 steps and CFG 7.5 at 512 × 512.

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) on the first 100 prompts using the same reference photo for every image.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ecomid_sdxl
```
