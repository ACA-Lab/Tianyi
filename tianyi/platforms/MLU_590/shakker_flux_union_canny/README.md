# Shakker Labs FLUX.1-dev Union Pro Canny on MLU590

[FLUX.1-dev Union Pro](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro/tree/b8f5aa82147723080efc9221f4fa5cc030dd38c4) uses the edges of a reference photo to guide image generation. The launcher downloads the pinned ControlNet and the [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files). It resizes the reference to 512 × 512, applies Canny thresholds 100 and 200, and runs 24 denoising steps with guidance 3.5.

## Inference

Example input · [bench.jpg](../../../models/shakker_flux_union_canny/bench.jpg)

```bash
bash tianyi/platforms/MLU_590/shakker_flux_union_canny/run.sh \
  --image /workspace/tianyi/models/shakker_flux_union_canny/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

## Evaluation

GenEval pairs the first 100 prompts with [COCO val2014 crops](../../../../evaluation/geneval/coco_val2014_553.jsonl).
The evaluator downloads the reference images and uses seeds 42–141.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_flux_union_canny
```

Add `--full` to evaluate all 553 prompts.
