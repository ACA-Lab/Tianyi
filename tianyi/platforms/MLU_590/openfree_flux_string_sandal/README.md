# FLUX String Sandal LoRA on MLU590

This FLUX.1-dev LoRA generates product images of sandals with string straps. The MLU recipe applies the adapter to FLUX.1-dev in FP16. It generates 1024 × 1024 images with 28 steps, guidance 3.5 and CPU-seeded noise. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/summary) · [LoRA](https://huggingface.co/openfree/string-sandal/blob/520ee84da2e1a23081510c6ceeeb5adafaba8dfe/string-sandal.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/openfree_flux_string_sandal/sample.png`.

```sh
bash tianyi/platforms/MLU_590/openfree_flux_string_sandal/run.sh \
  --prompt 'a pair of string sandals on a wooden bench' --seed 42 --output /outputs/openfree_flux_string_sandal/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.78125**, with 73/80 and 13/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_string_sandal
```

Images, detector results and `geneval_metrics.json` go to `outputs/openfree_flux_string_sandal/geneval100-mlu590/`.
