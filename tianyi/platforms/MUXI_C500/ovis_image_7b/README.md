# Ovis-Image-7B on MetaX C500

[Ovis-Image-7B](https://huggingface.co/ATH-MaaS/Ovis-Image-7B) generates images from text prompts. It shares the [A100 settings](../../../models/ovis_image_7b/config.json) for BF16 inference with CPU offload, 20 steps and guidance 4 at 512 × 512.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the model from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/ovis_image_7b/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts with CPU seeds 42–141. The CPU detector scores one generated image per prompt. Both platforms scored 0.91875.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ovis_image_7b
```
