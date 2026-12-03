# TwinFlow Z-Image-Turbo

Generate 768 × 1024 images with the author’s UnifiedSampler at 4 steps, guidance 0 and one CPU noise seed per prompt. The native Z-Image architecture enables the auxiliary time embedding and keeps its BF16 transformer, text encoder and VAE on one A100. [Model](https://huggingface.co/inclusionAI/TwinFlow-Z-Image-Turbo/tree/bbb3e268784ed4349a49ca74a22fff1c29fb0646) · [Native sampler](https://github.com/inclusionAI/TwinFlow/tree/a109a71b19634d9c5d5c45c3587d36b19f014917)

```sh
bash tianyi/models/twinflow_z_image_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/twinflow_z_image_turbo/bench.png
```

GenEval accepted 80/80 single-object images and 17/20 two-object images across 100 prompts. Mean category accuracy was **0.925**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model twinflow_z_image_turbo
```
