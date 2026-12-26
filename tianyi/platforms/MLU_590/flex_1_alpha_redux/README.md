# Flex.1-alpha-Redux on MLU590

[Flex.1-alpha-Redux](https://huggingface.co/ostris/Flex.1-alpha-Redux) uses a reference photo and a text prompt to guide FLUX.1-dev. Accept the [FLUX.1-dev terms](https://huggingface.co/black-forest-labs/FLUX.1-dev) and set `HF_TOKEN` before the first run. The launcher downloads the [pinned weights](../../../models/flex_1_alpha_redux/config.json) from Hugging Face.

## Inference

The example generates a 1024 × 1024 image with 30 DEIS steps, the beta schedule and guidance 3.5.

Example input · [bench.jpg](../../../models/flex_1_alpha_redux/bench.jpg)

```bash
bash tianyi/platforms/MLU_590/flex_1_alpha_redux/run.sh \
  --image /workspace/tianyi/models/flex_1_alpha_redux/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/flex-redux.png
```

## GenEval

The evaluator pairs the first 100 prompts with their COCO reference images. Images are generated on MLU590 and scored on CPU in the same Docker image. The [GenEval](../../../../evaluation/geneval/README.md) score was **0.73750** on MLU590 and **0.74375** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model flex_1_alpha_redux
```
