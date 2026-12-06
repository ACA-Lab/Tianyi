# FLUX Pepe LoRA on MLU590

This FLUX.1-dev LoRA generates illustrations of Pepe the Frog from text. The MLU recipe applies the adapter to FLUX.1-dev in FP16. It generates 1024 × 1024 images with 28 steps, guidance 3.5 and CPU-seeded noise. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/summary) · [LoRA](https://huggingface.co/openfree/pepe/blob/1fd59fefe05048d3ab24f18391683e27a0e53590/pepe.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/openfree_flux_pepe/sample.png`.

```sh
bash tianyi/platforms/MLU_590/openfree_flux_pepe/run.sh \
  --prompt 'Pepe the Frog holding a small umbrella in the rain' --seed 42 --output /outputs/openfree_flux_pepe/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.63125**, with 65/80 and 9/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_pepe
```

Images, detector results and `geneval_metrics.json` go to `outputs/openfree_flux_pepe/geneval100-mlu590/`.
