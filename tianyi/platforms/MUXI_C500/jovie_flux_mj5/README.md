# Jovie MJ5 FLUX LoRA on MetaX C500

[Jovie MJ5](https://huggingface.co/Jovie/Midjourney/tree/f231dd808a1112434d465bf24c8d05d5523f89d4)
is a style adapter for [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).
The C500 runner uses the [A100 settings](../../../models/jovie_flux_mj5/config.json)
for 512 × 512 images, 50 FlowMatch Euler steps and guidance 7.5. Sampling
runs in FP16 and the VAE decodes in FP32.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the base model from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/jovie_flux_mj5/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Generate one image per prompt with CPU seeds 42–141 and score the first
100 [GenEval prompts](../../../../evaluation/geneval/README.md).

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model jovie_flux_mj5
```
