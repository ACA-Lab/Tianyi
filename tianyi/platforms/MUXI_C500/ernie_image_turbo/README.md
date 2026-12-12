# ERNIE Image Turbo on MetaX C500

ERNIE Image Turbo uses a language model to expand each prompt before
generating an image. The [shared loader](../../../models/ernie_image_pipeline.py)
downloads [Baidu's weights](https://huggingface.co/baidu/ERNIE-Image-Turbo/tree/bc68c81e2a1730a394d5fc9fae70713dee940140)
and moves components between the CPU and one C500. The prompt enhancer,
text encoder and transformer run in BF16. The VAE decodes tiles in FP32.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The runner uses
the [A100 settings](../../../models/ernie_image_turbo/config.json) of
848 × 1264, eight FlowMatch Euler steps and guidance 1.

```sh
bash tianyi/platforms/MUXI_C500/ernie_image_turbo/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141. Each seed initializes both prompt enhancement and the
CPU latent generator. The prompt enhancer samples the expanded text, so
the wording can differ between platforms.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ernie_image_turbo
```
