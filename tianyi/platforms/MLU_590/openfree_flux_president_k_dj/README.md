# FLUX President K-DJ LoRA on MLU590

This FLUX.1-dev LoRA is a portrait adapter trained on images of Kim Dae-jung. The MLU recipe applies the adapter to FLUX.1-dev in FP16. It generates 1024 × 1024 images with 28 steps, guidance 3.5 and CPU-seeded noise. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/summary) · [LoRA](https://huggingface.co/openfree/president-k-dj/blob/b36681f9579a91b539e9e7b4ab30bd48147d2181/president-k-dj.safetensors)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from the linked repositories. With the default output mount, this command writes `outputs/openfree_flux_president_k_dj/sample.png`.

```sh
bash tianyi/platforms/MLU_590/openfree_flux_president_k_dj/run.sh \
  --prompt 'a formal portrait of Kim Dae-jung in a library' --seed 42 --output /outputs/openfree_flux_president_k_dj/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.82500**, with 76/80 and 14/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_president_k_dj
```

Images, detector results and `geneval_metrics.json` go to `outputs/openfree_flux_president_k_dj/geneval100-mlu590/`.
