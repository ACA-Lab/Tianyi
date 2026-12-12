# Anything v4.0 on MetaX C500

Anything v4.0 is a Stable Diffusion 1.5 model for anime illustrations.
The C500 runner uses the [A100 configuration](../../../models/anything_v4/config.json)
to generate 512 × 512 images in 50 PNDM steps with guidance 7.5 and an
empty negative prompt. The text encoder and U-Net run in FP16. The VAE
decodes in FP32.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
the [pruned checkpoint](https://huggingface.co/xyn-ai/anything-v4.0/blob/2762eec42d63d5c7bc54d57cf30b631319729231/anything-v4.0-pruned.safetensors)
and [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14).

```sh
bash tianyi/platforms/MUXI_C500/anything_v4/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Generate and score one image per prompt for the first 100
[GenEval prompts](../../../../evaluation/geneval/README.md).
Both platforms use CPU seeds 42–141.

C500 scored 0.6625 (74/80 single-object and 8/20 two-object prompts).
A100 scored 0.66875 (75/80 single-object and 8/20 two-object prompts).

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anything_v4
```
