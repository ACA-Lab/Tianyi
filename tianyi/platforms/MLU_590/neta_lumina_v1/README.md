# Neta Lumina v1.0 on MLU590

Neta Lumina v1.0 is a text-to-image model for anime illustration. The ComfyUI graph uses the all-in-one checkpoint to generate 1024 × 1024 images in 30 steps with CFG 5.

## Inference

The launcher downloads the [checkpoint from ModelScope](https://modelscope.cn/models/neta-art/Neta-Lumina/files) and writes the image to `outputs/bench.png`.

```sh
bash tianyi/platforms/MLU_590/neta_lumina_v1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

GenEval scores 100 prompts on CPU using the shared image. The archived MLU590 score was **0.6875**. The evaluator writes `geneval_metrics.json` under `outputs/neta_lumina_v1/geneval100-mlu590/`.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model neta_lumina_v1
```
