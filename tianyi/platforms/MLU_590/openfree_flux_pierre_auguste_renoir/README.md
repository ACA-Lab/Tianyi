# FLUX Pierre-Auguste Renoir LoRA on MLU590

This FLUX.1-dev LoRA generates images in a Renoir-style Impressionist palette. The MLU recipe applies the adapter to FLUX.1-dev in FP16. It generates 1024 × 1024 images with 28 steps, guidance 3.5 and CPU-seeded noise. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/summary) · [LoRA](https://huggingface.co/openfree/pierre-auguste-renoir/blob/6ee541bec52ca5bf1bbbe00c962523fdf5c3182c/pierre-auguste-renoir.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/openfree_flux_pierre_auguste_renoir/sample.png`.

```sh
bash tianyi/platforms/MLU_590/openfree_flux_pierre_auguste_renoir/run.sh \
  --prompt 'an impressionist painting of a family at a garden table' --seed 42 --output /outputs/openfree_flux_pierre_auguste_renoir/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.84375**, with 75/80 and 15/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_pierre_auguste_renoir
```

Images, detector results and `geneval_metrics.json` go to `outputs/openfree_flux_pierre_auguste_renoir/geneval100-mlu590/`.
